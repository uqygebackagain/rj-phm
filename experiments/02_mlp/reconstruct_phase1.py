"""重建 Phase 1 CSV 并补跑 F5 缺失的第 3 次 seed=456"""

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
TARGET_COLS = get_columns("exhaust_thermocouple")
EXTRA_COLS = ["RJDCS.G2_TNH_v"]

FEATURE_SETS = {
    "F1": ["RJDCS.G2_DWATT", "RJDCS.G2_AFQ", "RJDCS.G2_FQG"],
    "F2": ["RJDCS.G2_DWATT", "RJDCS.G2_AFQ", "RJDCS.G2_FQG", "RJDCS.G2_CTD", "RJDCS.G2_CPD"],
    "F3": ["RJDCS.G2_DWATT", "RJDCS.G2_AFQ", "RJDCS.G2_FQG", "RJDCS.G2_CSGV"],
    "F4": ["RJDCS.G2_DWATT", "RJDCS.G2_AFQ", "RJDCS.G2_FQG", "RJDCS.G2_CTIM", "RJDCS.G2_RHUM"],
    "F5": ALL_CANDIDATES,
}

# ── 从第一次运行的输出重建的 Phase 1 结果 ──
# 格式: (fname, arch, n_feats, n_params, [3 val_mses], [3 epochs], [3 times], [3 train_mses])
PHASE1_RAW = [
    (
        "F1",
        "N2",
        3,
        11395,
        [0.072574, 0.071340, 0.071555],
        [94, 92, 91],
        [342.2, 347.0, 382.7],
        [0.089244, 0.089520, 0.089235],
    ),
    (
        "F2",
        "N2",
        5,
        11587,
        [0.020389, 0.020040, 0.019983],
        [91, 85, 97],
        [340.9, 416.0, 546.0],
        [0.038314, 0.037884, 0.038599],
    ),
    (
        "F3",
        "N2",
        4,
        11491,
        [0.023780, 0.024598, 0.023256],
        [96, 95, 86],
        [417.5, 419.9, 470.2],
        [0.042519, 0.043439, 0.041939],
    ),
    (
        "F4",
        "N2",
        5,
        11587,
        [0.019229, 0.018894, 0.019096],
        [100, 92, 95],
        [427.5, 325.1, 336.4],
        [0.038341, 0.037290, 0.038810],
    ),
    # F5 seed=456 缺 — 下面补跑
]

output_dir = Path(__file__).resolve().parent
p1_path = output_dir / "ablation_phase1.csv"

# 加载数据
print("加载数据 2025-01 high_load...")
all_cols = ALL_CANDIDATES + TARGET_COLS + EXTRA_COLS
df = pd.DataFrame()  # placeholder
from src.preprocessing.conditions import load_periods

df = load_periods([(2025, 1)], "high_load", columns=all_cols)
print(f"  行数: {len(df):,}")
X_full = df[ALL_CANDIDATES].values.astype(float)
y = df[TARGET_COLS].values.astype(float)
y[y < 0] = np.nan
valid = ~np.isnan(X_full).any(axis=1) & ~np.isnan(y).any(axis=1)
X_full, y = X_full[valid], y[valid]
print(f"  有效样本: {len(X_full):,}")

# 补跑 F5 seed=456
print("\n补跑 F5 seed=456 ...")
Xi = X_full  # F5 = all 8 candidates
detector = MLPDetector(
    feature_cols=ALL_CANDIDATES,
    random_seed=456,
    patience=10,
    max_epochs=100,
)
t0 = time.time()
detector.fit(Xi, y, verbose=True)
elapsed = time.time() - t0
f5_mse_3 = float(detector.best_val_loss_)
f5_epoch_3 = int(detector.convergence_epoch_)
f5_train_3 = float(detector.train_history_[-1][1])
print(f"  F5 seed=456: val_mse={f5_mse_3:.6f}, epoch={f5_epoch_3}, {elapsed:.1f}s")

# 完整 F5
F5_RAW = (
    "F5",
    "N2",
    8,
    12035,
    [0.016212, 0.016084, f5_mse_3],
    [91, 80, f5_epoch_3],
    [347.2, 416.0, elapsed],
    [0.034272, 0.034324, f5_train_3],
)

all_raw = PHASE1_RAW + [F5_RAW]

# 构建 CSV
rows = []
for fname, arch, n_feats, n_params, vmses, epochs, times, trains in all_raw:
    m_mse = float(np.mean(vmses))
    s_mse = float(np.std(vmses))
    m_train = float(np.mean(trains))
    gap = m_train - m_mse
    rows.append(
        {
            "feature_set": fname,
            "arch_name": arch,
            "n_features": n_feats,
            "n_params": n_params,
            "val_mse_1": vmses[0],
            "val_mse_2": vmses[1],
            "val_mse_3": vmses[2],
            "mean_val_mse": m_mse,
            "std_val_mse": s_mse,
            "mean_train_mse": m_train,
            "train_val_gap": gap,
            "epoch_1": epochs[0],
            "epoch_2": epochs[1],
            "epoch_3": epochs[2],
            "mean_epochs": float(np.mean(epochs)),
            "mean_time": float(np.mean(times)),
        }
    )

df_p1 = pd.DataFrame(rows)
df_p1.to_csv(p1_path, index=False)
print(f"\nPhase 1 CSV 已保存: {p1_path}")
print(df_p1[["feature_set", "mean_val_mse", "std_val_mse", "mean_epochs", "mean_time"]].to_string())
