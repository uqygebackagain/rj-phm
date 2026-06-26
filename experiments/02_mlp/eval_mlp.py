"""MLP 检测器评估 — 使用 ModelRegistry"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.data_sources import read_dataframe
from src.preprocessing.stage_boundaries import detect_cycles, get_stage
from src.models.registry import ModelRegistry
from src.models.mlp import DEFAULT_FEATURE_COLS

TTXD_COLS = sorted(c for c in read_dataframe(2025, 1).columns if "TTXD1_" in c)
SENSOR_NAMES = [c.replace("G2_", "") for c in TTXD_COLS]


def extract_s5_xy(df):
    cycles = detect_cycles(df)
    X_list, Y_list = [], []
    for label, c in cycles.iterrows():
        t0, t1 = get_stage(c, "S5")
        if t0 is None:
            continue
        seg = df.loc[t0:t1]
        x = seg[DEFAULT_FEATURE_COLS].values.astype(float)
        y = seg[TTXD_COLS].values.astype(float)
        y[y < 0] = np.nan
        valid = ~np.isnan(x).any(axis=1) & ~np.isnan(y).any(axis=1)
        if not valid.any():
            continue
        X_list.append(x[valid])
        Y_list.append(y[valid])
    if not X_list:
        return np.empty((0, len(DEFAULT_FEATURE_COLS))), np.empty((0, len(TTXD_COLS)))
    return np.concatenate(X_list), np.concatenate(Y_list)


def evaluate_model(model_id, target_year, target_month):
    detector, meta = ModelRegistry.load(model_id)
    thresholds = meta.get("thresholds", {})

    df = read_dataframe(target_year, target_month)
    X, Y = extract_s5_xy(df)
    if len(X) == 0:
        return None

    scores = detector.anomaly_score(X, Y)
    residuals = detector.residual(X, Y)

    return {
        "model_id": model_id,
        "detector": detector,
        "meta": meta,
        "n_test": len(X),
        "mse_mean": float(scores.mean()),
        "mse_median": float(np.median(scores)),
        "mae_mean": float(np.mean(residuals)),
        "p95_rate": float((scores > thresholds.get("p95", np.inf)).mean() * 100),
        "p99_rate": float((scores > thresholds.get("p99", np.inf)).mean() * 100),
        "thresholds": thresholds,
        "per_sensor_mae": np.mean(residuals, axis=0),
    }


def sensor_breakdown(residuals_mean):
    ranked = np.argsort(residuals_mean)[::-1]
    print(f"\n{'传感器':<14} {'MAE均值':<10}")
    print(f"{'─' * 24}")
    for idx in ranked[:10]:
        print(f"{SENSOR_NAMES[idx]:<14} {residuals_mean[idx]:<10.2f}")


def per_cycle_report(detector, df, thresholds):
    test_cycles = detect_cycles(df)
    rows = []
    for label, c in test_cycles.iterrows():
        s0, s1 = get_stage(c, "S5")
        if s0 is None:
            continue
        seg = df.loc[s0:s1]
        x = seg[DEFAULT_FEATURE_COLS].values.astype(float)
        y = seg[TTXD_COLS].values.astype(float)
        y[y < 0] = np.nan
        valid = ~np.isnan(x).any(axis=1) & ~np.isnan(y).any(axis=1)
        if not valid.any():
            continue
        X_c, Y_c = x[valid], y[valid]
        scores = detector.anomaly_score(X_c, Y_c)
        rows.append(
            {
                "cycle": label,
                "n": len(X_c),
                "mse_mean": float(scores.mean()),
                "p95_rate": float((scores > thresholds.get("p95", np.inf)).mean() * 100),
            }
        )
    if not rows:
        return

    df_c = pd.DataFrame(rows)
    print(f"\n{'循环':<8} {'行数':<6} {'MSE均':<9} {'>P95':<8} {'告警':<6}")
    print("-" * 37)
    for _, r in df_c.iterrows():
        flag = " ⚠" if r["p95_rate"] > 10 else ""
        print(f"{r['cycle']:<8} {r['n']:<6} {r['mse_mean']:<9.4f} {r['p95_rate']:<8.1f}{flag:<6}")


def main():
    target_year, target_month = 2026, 4

    strategies = {
        "同比 YoY (2025-04)": ModelRegistry.find(
            "yoy", target_year, target_month, detector_type="mlp"
        ),
        "长期趋势 (2025全年)": ModelRegistry.find(
            "trend", target_year, target_month, detector_type="mlp"
        ),
    }

    print("=" * 72)
    print(f"MLP 检测器评估：{target_year}-{target_month:02d} 测试")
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

    if not results:
        print("\n没有可评估的模型。请先运行 train_models.py")
        return

    print(f"\n{'─' * 72}")
    print(
        f"{'策略':<22} {'行数':<7} {'MSE均':<9} {'MSE中位':<9} {'MAE均':<9} {'>P95':<8} {'>P99':<8}"
    )
    print(f"{'─' * 72}")
    for name, r in results.items():
        print(
            f"{name:<22} {r['n_test']:<7,} {r['mse_mean']:<9.4f} {r['mse_median']:<9.4f} "
            f"{r['mae_mean']:<9.2f} {r['p95_rate']:<8.1f} {r['p99_rate']:<8.1f}"
        )

    for name, r in results.items():
        print(f"\n{'─' * 72}")
        print(f"传感器 MAE 分解 — {name}")
        print(f"{'─' * 72}")
        sensor_breakdown(r["per_sensor_mae"])

    print(f"\n{'─' * 72}")
    print("按循环告警明细（采用全年模型）")
    print(f"{'─' * 72}")
    full_r = results.get("长期趋势 (2025全年)")
    if full_r:
        df_cycles = read_dataframe(target_year, target_month)
        per_cycle_report(full_r["detector"], df_cycles, full_r["thresholds"])


if __name__ == "__main__":
    main()
