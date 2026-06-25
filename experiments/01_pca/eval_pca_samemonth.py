"""PCA 同月对比：2025-04 训练 → 2026-04 测试"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.data_sources import read_dataframe
from src.preprocessing.stage_boundaries import detect_cycles, get_stage
from src.models.pca import PCADetector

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
    mask_low = p_arr < power_thresh
    r[mask_low & (np.abs(dp) > dp_thresh)] = "transition"
    return r


def compute_limits(t2, spe, alpha=0.99):
    return {
        "t2_p95": np.quantile(t2, 0.95),
        "t2_p99": np.quantile(t2, alpha),
        "spe_p95": np.quantile(spe, 0.95),
        "spe_p99": np.quantile(spe, alpha),
    }


# ── 训练：2025-04 ──
print("=" * 60)
print("训练：2025-04 (同月对比)")
X_train_raw, p_train = extract_s5_data(read_dataframe(2025, 4))
regime_train = classify_regime(p_train)
steady_mask = regime_train == "steady"
X_train = X_train_raw[steady_mask]
print(f"  S5 总计: {len(X_train_raw):,} 行")
print(f"  稳态: {len(X_train):,} 行 ({len(X_train) / len(X_train_raw) * 100:.1f}%)")

d = PCADetector(n_components=0.95)
d.fit(X_train)
n_pcs = d.pca_.n_components_
print(f"\n保留主成分: {n_pcs} (输入 {X_train.shape[1]} 维)")
print(f"解释方差: {d.pca_.explained_variance_ratio_.sum():.3f}")

train_t2 = d.anomaly_score(X_train)
train_spe = d.residual(X_train)
limits = compute_limits(train_t2, train_spe)
print(
    f"\n训练集 T²: 均值={train_t2.mean():.2f}, P95={limits['t2_p95']:.2f}, P99={limits['t2_p99']:.2f}"
)
print(
    f"训练集 SPE: 均值={train_spe.mean():.4f}, P95={limits['spe_p95']:.4f}, P99={limits['spe_p99']:.4f}"
)

# ── 测试：2026-04 ──
print("\n" + "=" * 60)
print("测试：2026-04")
X_test, p_test = extract_s5_data(read_dataframe(2026, 4))
cycles_test = detect_cycles(read_dataframe(2026, 4))
regime_test = classify_regime(p_test)
X_test_steady = X_test[regime_test == "steady"]
X_test_transition = X_test[regime_test == "transition"]

test_t2 = d.anomaly_score(X_test)
test_spe = d.residual(X_test)
test_t2_steady = d.anomaly_score(X_test_steady)
test_spe_steady = d.residual(X_test_steady) if len(X_test_steady) > 0 else np.array([])

print(f"  数据: {len(X_test):,} 行, {len(cycles_test)} 循环")
print(f"  稳态: {len(X_test_steady):,} 行, 过渡: {len(X_test_transition):,} 行")

# ── 超限分析 ──
print("\n" + "=" * 60)
print("超限分析（与全年训练对比）")

results = {}
for name, t2, spe in [("全量", test_t2, test_spe), ("稳态", test_t2_steady, test_spe_steady)]:
    if len(t2) == 0:
        continue
    results[name] = {
        "t2_p95_rate": (t2 > limits["t2_p95"]).mean() * 100,
        "t2_p99_rate": (t2 > limits["t2_p99"]).mean() * 100,
        "spe_p95_rate": (spe > limits["spe_p95"]).mean() * 100,
        "spe_p99_rate": (spe > limits["spe_p99"]).mean() * 100,
        "t2_mean": t2.mean(),
        "spe_mean": spe.mean(),
    }
    print(f"\n  {name} (同月训练):")
    print(
        f"    T² 超 P95: {results[name]['t2_p95_rate']:.1f}% | 超 P99: {results[name]['t2_p99_rate']:.1f}%"
    )
    print(
        f"    SPE 超 P95: {results[name]['spe_p95_rate']:.1f}% | 超 P99: {results[name]['spe_p99_rate']:.1f}%"
    )
    print(f"    T² 均值: {results[name]['t2_mean']:.2f} (训练: {train_t2.mean():.2f})")
    print(f"    SPE 均值: {results[name]['spe_mean']:.4f} (训练: {train_spe.mean():.4f})")

# 全年训练结果（硬编码前面实验的输出）
prev = {
    "t2_p95_rate": 9.7,
    "t2_p99_rate": 2.1,
    "spe_p95_rate": 65.0,
    "spe_p99_rate": 21.2,
    "t2_mean": 1.69,
    "spe_mean": 1.1072,
}
print(f"\n  [对比] 全量 (全年训练):")
print(f"    T² 超 P95: {prev['t2_p95_rate']:.1f}% | 超 P99: {prev['t2_p99_rate']:.1f}%")
print(f"    SPE 超 P95: {prev['spe_p95_rate']:.1f}% | 超 P99: {prev['spe_p99_rate']:.1f}%")
print(f"    T² 均值: {prev['t2_mean']:.2f} | SPE 均值: {prev['spe_mean']:.4f}")

# ── 结论判断 ──
improvement = prev["spe_p95_rate"] - results["全量"]["spe_p95_rate"]
print("\n" + "=" * 60)
if improvement > 20:
    print(
        f"结论: SPE 超 P95 率从 {prev['spe_p95_rate']:.1f}% → {results['全量']['spe_p95_rate']:.1f}% (改善 {improvement:.1f}%)"
    )
    print("      季节性因素显著，建议按季度或同月训练检测器。")
elif improvement > 5:
    print(
        f"结论: SPE 超 P95 率从 {prev['spe_p95_rate']:.1f}% → {results['全量']['spe_p95_rate']:.1f}% (改善 {improvement:.1f}%)"
    )
    print("      部分改善，但仍有系统偏差，可能混合了真实退化。")
else:
    print(
        f"结论: SPE 超 P95 率从 {prev['spe_p95_rate']:.1f}% → {results['全量']['spe_p95_rate']:.1f}% (改善 {improvement:.1f}%)"
    )
    print("      季节性因素非主因，更可能是硬件退化或传感器漂移。")
