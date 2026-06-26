"""导出 PCA 仪表盘 JSON 数据。

运行: uv run experiments/01_pca/export_dashboard.py [--retrain]
输出: dashboard/{summary,heatmap,cycles,sensors}.json（与脚本同目录）

选项:
  --retrain  强制重新训练 PCA 模型（默认复用已注册模型）
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.data_sources import read_dataframe
from src.models.pca import PCADetector
from src.models.registry import ModelRegistry
from src.preprocessing.stage_boundaries import detect_cycles, get_stage

parser = argparse.ArgumentParser(description="导出 PCA 仪表盘 JSON 数据")
parser.add_argument(
    "--retrain", action="store_true", help="强制重新训练 PCA 模型（默认复用已注册模型）"
)
args = parser.parse_args()

OUT_DIR = Path(__file__).parent / "dashboard"
OUT_DIR.mkdir(parents=True, exist_ok=True)

POWER_COL = "RJDCS.G2_DWATT"
TTXD_COLS = sorted(c for c in read_dataframe(2025, 1).columns if "TTXD1_" in c)
SENSOR_NAMES = [c.replace("G2_", "") for c in TTXD_COLS]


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
    X = np.concatenate(X_list) if X_list else np.empty((0, len(TTXD_COLS)))
    p = np.concatenate(p_list) if p_list else np.array([])
    return X, p


def classify_regime(power, power_thresh=200, dp_thresh=0.3):
    p_arr = np.asarray(power, dtype=float)
    smooth = pd.Series(p_arr).rolling(11, center=True, min_periods=1).mean()
    smooth = np.asarray(smooth, dtype=float)
    dp = np.gradient(smooth) / 2
    r = np.full(len(p_arr), "steady", dtype=object)
    r[(p_arr < power_thresh) & (np.abs(dp) > dp_thresh)] = "transition"
    return r


def compute_limits(t2, spe):
    return {
        "t2_p95": float(np.quantile(t2, 0.95)),
        "t2_p99": float(np.quantile(t2, 0.99)),
        "spe_p95": float(np.quantile(spe, 0.95)),
        "spe_p99": float(np.quantile(spe, 0.99)),
    }


def sensor_contribution(detector, X):
    X_scaled = detector.scaler_.transform(X)
    X_recon = detector.pca_.inverse_transform(detector.pca_.transform(X_scaled))
    residuals = X_scaled - X_recon
    col_spe = (residuals**2).sum(axis=0)
    total = col_spe.sum()
    return col_spe / total if total > 0 else col_spe


def evaluate_model(model_id, target_year, target_month):
    detector, meta = ModelRegistry.load(model_id)
    thresholds = meta.get("thresholds", {})

    df = read_dataframe(target_year, target_month)
    X, p = extract_s5_data(df)
    if len(X) == 0:
        return None

    t2 = detector.anomaly_score(X)
    spe = detector.residual(X)

    return {
        "model_id": model_id,
        "n_test": len(X),
        "t2_mean": round(float(t2.mean()), 4),
        "spe_mean": round(float(spe.mean()), 4),
        "t2_p95_rate": round(float((t2 > thresholds.get("t2_p95", np.inf)).mean() * 100), 2),
        "t2_p99_rate": round(float((t2 > thresholds.get("t2_p99", np.inf)).mean() * 100), 2),
        "spe_p95_rate": round(float((spe > thresholds.get("spe_p95", np.inf)).mean() * 100), 2),
        "spe_p99_rate": round(float((spe > thresholds.get("spe_p99", np.inf)).mean() * 100), 2),
        "thresholds": {k: round(v, 4) for k, v in thresholds.items()},
        "_detector": detector,
        "_X": X,
    }


# ── 1. Summary: 三种策略对比 ──
print("=" * 60)
print("导出: summary.json — 策略对比")
print("=" * 60)

target_year, target_month = 2026, 4
strategies_def = {
    "同比 YoY": ("yoy", {}),
    "长期趋势": ("trend", {}),
    "环比 MoM": ("mom", {"n_months": 3}),
}

strategies_data = []
full_year_result = None

for name, (strat, kwargs) in strategies_def.items():
    model_id = ModelRegistry.find(strat, target_year, target_month, **kwargs)
    if model_id is None:
        print(f"  {name}: 未找到模型")
        continue
    print(f"  {name}: {model_id}")
    r = evaluate_model(model_id, target_year, target_month)
    if r is None:
        continue
    entry = {k: v for k, v in r.items() if not k.startswith("_")}
    entry["strategy"] = name
    strategies_data.append(entry)
    if strat == "trend":
        full_year_result = r

# 传感器贡献 (用全年模型)
sensor_data = []
if full_year_result is not None:
    contrib = sensor_contribution(full_year_result["_detector"], full_year_result["_X"])
    ranked = np.argsort(contrib)[::-1]
    sensor_data = [
        {
            "name": SENSOR_NAMES[idx],
            "display_name": f"#{SENSOR_NAMES[idx].split('_')[-1]}",
            "full_name": f"排气热电偶 #{SENSOR_NAMES[idx].split('_')[-1]}",
            "contribution_pct": round(float(contrib[idx]) * 100, 2),
        }
        for idx in ranked[:20]
    ]

summary = {
    "target": f"{target_year}-{target_month:02d}",
    "strategies": strategies_data,
    "sensors_top20": sensor_data,
}

with open(OUT_DIR / "summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(f"  → {OUT_DIR / 'summary.json'}")

# 同时输出 .js 文件供 HTML <script> 标签加载（兼容 file:// 协议）
with open(OUT_DIR / "summary.js", "w", encoding="utf-8") as f:
    f.write("var SUMMARY_DATA = ")
    json.dump(summary, f, ensure_ascii=False)
    f.write(";")
print(f"  → {OUT_DIR / 'summary.js'}")


# ── 2. Heatmap: 滚动月 SPE 超限率矩阵 ──
print("\n" + "=" * 60)
print("导出: heatmap.json — 滚动月训练 SPE 超限率矩阵")
print("=" * 60)

heatmap = {
    "train_months": [],
    "test_months": [f"{m:02d}" for m in range(1, 13)],
    "p95": [],
    "p99": [],
}

for train_m in range(1, 13):
    model_id = f"pca_2025_{train_m:02d}"
    d = None
    limits: dict[str, float] = {}

    # 默认复用已注册模型
    if not args.retrain:
        try:
            d, meta = ModelRegistry.load(model_id)
            th = meta.get("thresholds", {})
            limits = {
                "t2_p95": th.get("t2_p95", np.inf),
                "t2_p99": th.get("t2_p99", np.inf),
                "spe_p95": th.get("spe_p95", np.inf),
                "spe_p99": th.get("spe_p99", np.inf),
            }
            print(f"  复用模型 {model_id}")
        except Exception:
            d = None

    if d is None:
        # 无已注册模型或强制重新训练
        df_train = read_dataframe(2025, train_m)
        X_train, _ = extract_s5_data(df_train)
        if len(X_train) < 100:
            continue
        d = PCADetector(n_components=0.95)
        d.fit(X_train)
        train_t2 = d.anomaly_score(X_train)
        train_spe = d.residual(X_train)
        limits = compute_limits(train_t2, train_spe)
        print(f"  新训练 {model_id}: {len(X_train):,} 行")

    heatmap["train_months"].append(f"2025-{train_m:02d}")
    row_p95 = []
    row_p99 = []

    for test_m in range(1, 13):
        df_test = read_dataframe(2025, test_m)
        X_test, _ = extract_s5_data(df_test)
        if len(X_test) < 100:
            row_p95.append(None)
            row_p99.append(None)
            continue
        test_spe = d.residual(X_test)
        row_p95.append(round(float((test_spe > limits["spe_p95"]).mean() * 100), 1))
        row_p99.append(round(float((test_spe > limits["spe_p99"]).mean() * 100), 1))

    heatmap["p95"].append(row_p95)
    heatmap["p99"].append(row_p99)

with open(OUT_DIR / "heatmap.json", "w", encoding="utf-8") as f:
    json.dump(heatmap, f, ensure_ascii=False, indent=2)
print(f"  → {OUT_DIR / 'heatmap.json'}")

with open(OUT_DIR / "heatmap.js", "w", encoding="utf-8") as f:
    f.write("var HEATMAP_DATA = ")
    json.dump(heatmap, f, ensure_ascii=False)
    f.write(";")
print(f"  → {OUT_DIR / 'heatmap.js'}")


# ── 3. Cycles: 逐循环告警明细 (全年模型) ──
print("\n" + "=" * 60)
print("导出: cycles.json — 逐循环告警明细")
print("=" * 60)

cycles_data = []
if full_year_result is not None:
    detector = full_year_result["_detector"]
    thresholds = full_year_result["thresholds"]
    df_test = read_dataframe(target_year, target_month)
    test_cycles = detect_cycles(df_test)

    for label, c in test_cycles.iterrows():
        s0, s1 = get_stage(c, "S5")
        if s0 is None:
            continue
        seg = df_test.loc[s0:s1]
        vals = seg[TTXD_COLS].values.astype(float)
        vals[vals < 0] = np.nan
        mask = ~np.isnan(vals).any(axis=1)
        if not mask.any():
            continue
        X_c = vals[mask]
        t2_c = detector.anomaly_score(X_c)
        spe_c = detector.residual(X_c)
        cycles_data.append(
            {
                "cycle": label,
                "n": int(len(X_c)),
                "t2_mean": round(float(t2_c.mean()), 4),
                "spe_mean": round(float(spe_c.mean()), 4),
                "t2_p95_rate": round(
                    float((t2_c > thresholds.get("t2_p95", np.inf)).mean() * 100), 1
                ),
                "spe_p95_rate": round(
                    float((spe_c > thresholds.get("spe_p95", np.inf)).mean() * 100), 1
                ),
            }
        )

    print(f"  共 {len(cycles_data)} 个循环")

with open(OUT_DIR / "cycles.json", "w", encoding="utf-8") as f:
    json.dump(
        {"target": f"{target_year}-{target_month:02d}", "cycles": cycles_data},
        f,
        ensure_ascii=False,
        indent=2,
    )
print(f"  → {OUT_DIR / 'cycles.json'}")

cycles_js = {"target": f"{target_year}-{target_month:02d}", "cycles": cycles_data}
with open(OUT_DIR / "cycles.js", "w", encoding="utf-8") as f:
    f.write("var CYCLES_DATA = ")
    json.dump(cycles_js, f, ensure_ascii=False)
    f.write(";")
print(f"  → {OUT_DIR / 'cycles.js'}")

# ── 4. Sensor Cycle Heatmap: 单循环热电偶贡献热力图 ──
print("\n" + "=" * 60)
print("导出: sensor_cycle_heatmap.json — 单循环热电偶贡献热力图")
print("=" * 60)


def compute_sensor_cycle_contribution(detector, df):
    """对每个 cycle 的 S5 段单独计算 31 个热电偶的 SPE 贡献度（行归一化）"""
    test_cycles = detect_cycles(df)
    cycle_labels = []
    contrib_matrix = []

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

        X_scaled = detector.scaler_.transform(X_c)
        X_recon = detector.pca_.inverse_transform(detector.pca_.transform(X_scaled))
        residuals = X_scaled - X_recon
        col_spe = (residuals**2).sum(axis=0)
        total = col_spe.sum()
        if total > 0:
            contrib_pct = (col_spe / total * 100).round(2)
        else:
            contrib_pct = np.zeros(len(TTXD_COLS))

        cycle_labels.append(label)
        contrib_matrix.append(contrib_pct.tolist())

    return cycle_labels, contrib_matrix


sensor_cycle_data = {
    "target": f"{target_year}-{target_month:02d}",
    "cycles": [],
    "sensors": [f"#{c.split('_')[-1]}" for c in TTXD_COLS],
    "contributions": [],
}

if full_year_result is not None:
    detector = full_year_result["_detector"]
    df_test = read_dataframe(target_year, target_month)
    labels, matrix = compute_sensor_cycle_contribution(detector, df_test)
    sensor_cycle_data["cycles"] = labels
    sensor_cycle_data["contributions"] = matrix
    print(f"  共 {len(labels)} 个循环 × 31 热电偶")

with open(OUT_DIR / "sensor_cycle_heatmap.json", "w", encoding="utf-8") as f:
    json.dump(sensor_cycle_data, f, ensure_ascii=False, indent=2)
print(f"  → {OUT_DIR / 'sensor_cycle_heatmap.json'}")

with open(OUT_DIR / "sensor_cycle_heatmap.js", "w", encoding="utf-8") as f:
    f.write("var SENSOR_CYCLE_HEATMAP_DATA = ")
    json.dump(sensor_cycle_data, f, ensure_ascii=False)
    f.write(";")
print(f"  → {OUT_DIR / 'sensor_cycle_heatmap.js'}")

print("\n" + "=" * 60)
print("全部 JSON 导出完成")
print("=" * 60)
