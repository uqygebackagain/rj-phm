"""PCA 检测器评估 — 使用 ModelRegistry"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.data_sources import read_dataframe
from src.preprocessing.stage_boundaries import detect_cycles, get_stage
from src.models.registry import ModelRegistry

POWER_COL = "RJDCS.G2_DWATT"
TTXD_COLS = sorted(c for c in read_dataframe(2025, 1).columns if "TTXD1_" in c)
SENSOR_NAMES = [c.replace("G2_", "") for c in TTXD_COLS]
print(f"热电偶数量: {len(SENSOR_NAMES)}")
print(f"传感器列表: {SENSOR_NAMES[:5]}...{SENSOR_NAMES[-3:]}")


def extract_s5_data(df):
    cycles = detect_cycles(df)
    X_list, p_list = [], []
    for label, c in cycles.iterrows():
        t0, t1 = get_stage(c, "S5")
        if t0 is None:
            continue
        seg = df.loc[t0:t1]
        vals = seg[TTXD_COLS].values.astype(float)
        vals[vals < 0] = np.nan
        mask = ~np.isnan(vals).any(axis=1)
        if not mask.any():
            continue
        X_list.append(vals[mask])
        p_list.append(seg.loc[seg.index[mask], POWER_COL].values)

    if not X_list:
        return np.empty((0, len(TTXD_COLS))), np.empty(0)
    return np.concatenate(X_list), np.concatenate(p_list)


def classify_regime(power, power_thresh=200, dp_thresh=0.3):
    p_arr = np.asarray(power, dtype=float)
    smooth_arr = pd.Series(p_arr).rolling(11, center=True, min_periods=1).mean()
    smooth = np.asarray(smooth_arr, dtype=float)
    dp = np.gradient(smooth) / 2
    r = np.full(len(p_arr), "steady", dtype=object)
    r[(p_arr < power_thresh) & (np.abs(dp) > dp_thresh)] = "transition"
    return r


def evaluate_model(model_id, target_year, target_month):
    detector, meta = ModelRegistry.load(model_id)
    thresholds = meta.get("thresholds", {})

    df = read_dataframe(target_year, target_month)
    X, p = extract_s5_data(df)
    if len(X) == 0:
        return None

    regime = classify_regime(p)
    steady_mask = regime == "steady"

    t2 = detector.anomaly_score(X)
    spe = detector.residual(X)

    return {
        "model_id": model_id,
        "detector": detector,
        "meta": meta,
        "n_test": len(X),
        "n_steady": int(steady_mask.sum()),
        "t2_mean": float(t2.mean()),
        "spe_mean": float(spe.mean()),
        "t2_p95_rate": float((t2 > thresholds.get("t2_p95", np.inf)).mean() * 100),
        "t2_p99_rate": float((t2 > thresholds.get("t2_p99", np.inf)).mean() * 100),
        "spe_p95_rate": float((spe > thresholds.get("spe_p95", np.inf)).mean() * 100),
        "spe_p99_rate": float((spe > thresholds.get("spe_p99", np.inf)).mean() * 100),
        "thresholds": thresholds,
    }


def sensor_contribution(detector, X):
    """各传感器对 SPE 的贡献分解"""
    X_scaled = detector.scaler_.transform(X)
    X_recon = detector.pca_.inverse_transform(detector.pca_.transform(X_scaled))
    residuals = X_scaled - X_recon
    col_spe = (residuals**2).sum(axis=0)
    return col_spe / col_spe.sum()


def per_cycle_report(detector, df, thresholds, n_top=5):
    test_cycles = detect_cycles(df)
    rows = []
    for label, c in test_cycles.iterrows():
        s0, s1 = get_stage(c, "S5")
        if s0 is None:
            continue
        seg = df.loc[s0:s1]
        vals = seg[TTXD_COLS].values.astype(float)
        vals[vals < 0] = np.nan
        mask = ~np.isnan(vals).any(axis=1)
        if not mask.any():
            continue
        X_c = vals[mask]
        t2_c = detector.anomaly_score(X_c)
        spe_c = detector.residual(X_c)
        rows.append(
            {
                "cycle": label,
                "n": len(X_c),
                "t2_mean": float(t2_c.mean()),
                "spe_mean": float(spe_c.mean()),
                "t2_p95_rate": float((t2_c > thresholds.get("t2_p95", np.inf)).mean() * 100),
                "spe_p95_rate": float((spe_c > thresholds.get("spe_p95", np.inf)).mean() * 100),
            }
        )
    if not rows:
        return

    df_c = pd.DataFrame(rows)
    worst = df_c.nlargest(n_top, "spe_p95_rate")
    print(
        f"\n{'循环':<8} {'行数':<6} {'T²均':<7} {'SPE均':<9} {'T²>P95':<8} {'SPE>P95':<8} {'告警':<6}"
    )
    print("-" * 52)
    for _, r in df_c.iterrows():
        flag = " ⚠" if r["spe_p95_rate"] > 10 else ""
        print(
            f"{r['cycle']:<8} {r['n']:<6} {r['t2_mean']:<7.2f} {r['spe_mean']:<9.4f} "
            f"{r['t2_p95_rate']:<8.1f} {r['spe_p95_rate']:<8.1f}{flag:<6}"
        )
    print(f"\nSPE>P95 Top-{n_top}:")
    for _, r in worst.iterrows():
        print(f"  {r['cycle']:<6} {r['spe_p95_rate']:.1f}%")


def main():
    target_year, target_month = 2026, 4

    strategies = {
        "同比 YoY (2025-04)": ModelRegistry.find("yoy", target_year, target_month),
        "长期趋势 (2025全年)": ModelRegistry.find("trend", target_year, target_month),
        "环比 MoM (2025-02~04)": ModelRegistry.find("mom", target_year, target_month, n_months=3),
    }

    print("=" * 72)
    print(f"PCA 检测器评估：{target_year}-{target_month:02d} 测试")
    print("=" * 72)

    results = {}
    for name, model_id in strategies.items():
        if model_id is None:
            print(f"\n  {name}: ✗ 未找到模型")
            continue
        print(f"\n  加载模型: {model_id}")
        r = evaluate_model(model_id, target_year, target_month)
        if r is None:
            print(f"  {name}: ✗ 评估失败")
            continue
        results[name] = r

    # 对比表
    print(f"\n{'─' * 72}")
    print(
        f"{'策略':<22} {'行数':<7} {'稳态':<7} {'T²均':<7} {'SPE均':<9} "
        f"{'T²>P95':<8} {'SPE>P95':<8} {'SPE>P99':<8}"
    )
    print(f"{'─' * 72}")
    for name, r in results.items():
        print(
            f"{name:<22} {r['n_test']:<7,} {r['n_steady']:<7,} "
            f"{r['t2_mean']:<7.2f} {r['spe_mean']:<9.4f} "
            f"{r['t2_p95_rate']:<8.1f} {r['spe_p95_rate']:<8.1f} "
            f"{r['spe_p99_rate']:<8.1f}"
        )
    print(f"{'─' * 72}")

    # 阈值详情
    print(f"\n{'阈值':<22} {'T² P95':<9} {'T² P99':<9} {'SPE P95':<9} {'SPE P99':<9}")
    print(f"{'─' * 58}")
    for name, r in results.items():
        t = r["thresholds"]
        print(
            f"{name:<22} {t.get('t2_p95', 0):<9.2f} {t.get('t2_p99', 0):<9.2f} "
            f"{t.get('spe_p95', 0):<9.4f} {t.get('spe_p99', 0):<9.4f}"
        )

    # 传感器贡献分解
    print(f"\n{'─' * 72}")
    print("各传感器 SPE 贡献分解（采用全年模型）")
    print(f"{'─' * 72}")
    full_r = results.get("长期趋势 (2025全年)")
    if full_r:
        df_test = read_dataframe(target_year, target_month)
        X_test, _ = extract_s5_data(df_test)
        if len(X_test) > 0:
            contrib = sensor_contribution(full_r["detector"], X_test)
            ranked = np.argsort(contrib)[::-1]
            print(f"{'传感器':<14} {'贡献占比':<10}")
            print(f"{'─' * 24}")
            for idx in ranked[:10]:
                print(f"{SENSOR_NAMES[idx]:<14} {contrib[idx]:<10.4f}")

    # 按循环告警
    print(f"\n{'─' * 72}")
    print("按循环告警明细（采用全年模型）")
    print(f"{'─' * 72}")
    if full_r:
        df_cycles = read_dataframe(target_year, target_month)
        per_cycle_report(full_r["detector"], df_cycles, full_r["thresholds"])


if __name__ == "__main__":
    main()
