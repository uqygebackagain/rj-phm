"""滚动月训练-PCA：2025 逐月训练，看 SPE/T² 基线是否漂移"""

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


def compute_limits(t2, spe, alpha=0.99):
    return {
        "t2_p95": np.quantile(t2, 0.95),
        "t2_p99": np.quantile(t2, alpha),
        "spe_p95": np.quantile(spe, 0.95),
        "spe_p99": np.quantile(spe, alpha),
    }


results = []
all_months = list(range(1, 13))

for train_m in all_months:
    # 训练：当月
    df_train = read_dataframe(2025, train_m)
    X_train, _ = extract_s5_data(df_train)
    if len(X_train) < 100:
        continue

    d = PCADetector(n_components=0.95)
    d.fit(X_train)
    n_pcs = d.pca_.n_components_
    var_exp = d.pca_.explained_variance_ratio_.sum()

    # 当月自测
    train_t2 = d.anomaly_score(X_train)
    train_spe = d.residual(X_train)
    limits = compute_limits(train_t2, train_spe)

    row = {
        "train_month": f"2025-{train_m:02d}",
        "train_rows": len(X_train),
        "n_pcs": n_pcs,
        "var_exp": var_exp,
        "train_t2_mean": train_t2.mean(),
        "train_spe_mean": train_spe.mean(),
        "train_spe_p99": limits["spe_p99"],
        "train_spe_p95": limits["spe_p95"],
    }

    # 测试：后续所有月份（包括当月，作为基线）
    for test_m in range(train_m, 13):
        df_test = read_dataframe(2025, test_m)
        X_test, _ = extract_s5_data(df_test)
        if len(X_test) < 100:
            continue

        test_t2 = d.anomaly_score(X_test)
        test_spe = d.residual(X_test)

        row[f"test_{test_m:02d}_t2_mean"] = test_t2.mean()
        row[f"test_{test_m:02d}_t2_p95_rate"] = (test_t2 > limits["t2_p95"]).mean() * 100
        row[f"test_{test_m:02d}_t2_p99_rate"] = (test_t2 > limits["t2_p99"]).mean() * 100
        row[f"test_{test_m:02d}_spe_mean"] = test_spe.mean()
        row[f"test_{test_m:02d}_spe_p95_rate"] = (test_spe > limits["spe_p95"]).mean() * 100
        row[f"test_{test_m:02d}_spe_p99_rate"] = (test_spe > limits["spe_p99"]).mean() * 100

    results.append(row)
    print(f"训练 2025-{train_m:02d}: {len(X_train):>6,} 行, {n_pcs} PC, var={var_exp:.3f}")

# ── 输出摘要：每个训练月 → 后续各月 SPE 超 P95 率 ──
df = pd.DataFrame(results)
print("\n" + "=" * 100)
print("SPE 超 P95 率 (%)：训练月 → 后续各月")
print("=" * 100)

header = f"{'训练月':<8} {'行数':<7} {'P95':>6} " + "  ".join(f"{m:>5d}m" for m in range(1, 13))
print(header)
print("-" * len(header))

for _, r in df.iterrows():
    vals = "  ".join(f"{r.get(f'test_{m:02d}_spe_p95_rate', -1):>6.1f}" for m in range(1, 13))
    print(f"{r['train_month']:<8} {r['train_rows']:<7,} {r['train_spe_p95']:>6.3f} {vals}")

print("\n" + "=" * 100)
print("SPE 超 P99 率 (%)")
print("=" * 100)
for _, r in df.iterrows():
    vals = "  ".join(f"{r.get(f'test_{m:02d}_spe_p99_rate', -1):>6.1f}" for m in range(1, 13))
    print(f"{r['train_month']:<8} {r['train_rows']:<7,} {r['train_spe_p99']:>6.3f} {vals}")
