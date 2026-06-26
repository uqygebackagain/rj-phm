"""Phase 2: 架构消融 — F5 特征集 + N1~N5 架构"""

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.data_sources import get_columns
from src.models.mlp import MLPDetector
from src.preprocessing.conditions import load_periods

torch.set_num_threads(4)


def _estimate_params(n_in: int, hidden: tuple[int, ...], n_out: int) -> int:
    total = 0
    prev = n_in
    for h in hidden:
        total += prev * h + h
        prev = h
    total += prev * n_out + n_out
    return total


ARCHITECTURES = {
    "N1": {"hidden": (64,), "dropout": 0.2},
    "N2": {"hidden": (128, 64), "dropout": 0.2},
    "N3": {"hidden": (256, 128), "dropout": 0.2},
    "N4": {"hidden": (128, 64, 32), "dropout": 0.2},
    "N5": {"hidden": (128, 64), "dropout": 0.0},
    "N6": {"hidden": (512, 256), "dropout": 0.2},
}
SEEDS = [42, 123, 456]
MAX_EPOCHS = 100
PATIENCE = 10

TARGET_COLS = get_columns("exhaust_thermocouple")
ALL_CANDIDATES = [
    "RJDCS.G2_DWATT",
    "RJDCS.G2_AFQ",
    "RJDCS.G2_FQG",
    "RJDCS.G2_CTD",
    "RJDCS.G2_CPD",
    "RJDCS.G2_CSGV",
    "RJDCS.G2_CTIM",
    "RJDCS.G2_RHUM",
]

output_dir = Path(__file__).resolve().parent
p2_csv = output_dir / "ablation_phase2.csv"

print("加载数据 2025-01 high_load...")
df = load_periods(
    [(2025, 1)], "high_load", columns=ALL_CANDIDATES + TARGET_COLS + ["RJDCS.G2_TNH_v"]
)
print(f"  行数: {len(df):,}")
X = df[ALL_CANDIDATES].values.astype(float)
y = df[TARGET_COLS].values.astype(float)
y[y < 0] = np.nan
valid = ~np.isnan(X).any(axis=1) & ~np.isnan(y).any(axis=1)
X, y = X[valid], y[valid]
print(f"  有效样本: {len(X):,}")

# 尝试加载已存在的 CSV（断点续跑）
completed = set()
results: list[dict] = []
if p2_csv.exists():
    existing = pd.read_csv(p2_csv)
    for _, row in existing.iterrows():
        completed.add((row["arch_name"], row["seed"]))
    results = existing.to_dict("records")

for arch_id, arch_cfg in ARCHITECTURES.items():
    hidden_dims = arch_cfg["hidden"]
    dropout = arch_cfg["dropout"]
    for seed in SEEDS:
        if (arch_id, seed) in completed:
            print(f"  跳过 {arch_id} seed={seed} (已完成)")
            continue

        n_params_est = _estimate_params(len(ALL_CANDIDATES), hidden_dims, len(TARGET_COLS))
        detector = MLPDetector(
            feature_cols=ALL_CANDIDATES,
            hidden=hidden_dims,
            dropout=dropout,
            random_seed=seed,
            patience=PATIENCE,
            max_epochs=MAX_EPOCHS,
        )

        print(f"\n{arch_id} seed={seed}  (hidden={hidden_dims}, dropout={dropout})...")
        t0 = time.time()
        detector.fit(X, y, verbose=True)
        elapsed = time.time() - t0

        train_last = float(detector.train_history_[-1][1])
        results.append(
            {
                "arch_name": arch_id,
                "hidden_dims": str(hidden_dims),
                "dropout": dropout,
                "seed": seed,
                "val_mse": float(detector.best_val_loss_),
                "train_mse_last": train_last,
                "best_epoch": int(detector.convergence_epoch_),
                "n_params": n_params_est,
                "time_s": round(elapsed, 1),
            }
        )

        # 增量保存
        pd.DataFrame(results).to_csv(p2_csv, index=False)
        print(f"  结果已保存 ({len(results)} trials)")

if not results and completed:
    print("所有 trial 已完成，无需新计算。")

# 汇总
df_all = pd.read_csv(p2_csv)
summary = (
    df_all.groupby("arch_name")
    .agg(
        mean_val_mse=("val_mse", "mean"),
        std_val_mse=("val_mse", "std"),
        mean_epochs=("best_epoch", "mean"),
        mean_time=("time_s", "mean"),
        n_params=("n_params", "first"),
    )
    .reset_index()
)
summary = summary.sort_values("mean_val_mse")
print("\n" + "=" * 70)
print("Phase 2 汇总")
print("=" * 70)
print(f"{'Arch':<6} {'Param':<8} {'Val MSE':<12} {'Std':<10} {'Epochs':<8} {'Time(s)':<10}")
for _, r in summary.iterrows():
    print(
        f"{r['arch_name']:<6} {r['n_params']:<8} {r['mean_val_mse']:.6f}  {r['std_val_mse']:.6f}  {r['mean_epochs']:<8.0f} {r['mean_time']:<10.1f}"
    )
