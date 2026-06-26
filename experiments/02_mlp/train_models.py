"""批量训练 MLP 检测器并注册到 ModelRegistry"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.data_sources import read_dataframe
from src.preprocessing.stage_boundaries import detect_cycles, get_stage
from src.models.mlp import MLPDetector, DEFAULT_FEATURE_COLS
from src.models.registry import ModelRegistry

TTXD_COLS = sorted(c for c in read_dataframe(2025, 1).columns if "TTXD1_" in c)


def extract_s5_xy(df, feature_cols=None):
    if feature_cols is None:
        feature_cols = DEFAULT_FEATURE_COLS
    cycles = detect_cycles(df)
    X_list, Y_list = [], []
    for label, c in cycles.iterrows():
        t0, t1 = get_stage(c, "S5")
        if t0 is None:
            continue
        seg = df.loc[t0:t1]
        x = seg[feature_cols].values.astype(float)
        y = seg[TTXD_COLS].values.astype(float)
        y[y < 0] = np.nan
        valid = ~np.isnan(x).any(axis=1) & ~np.isnan(y).any(axis=1)
        if not valid.any():
            continue
        X_list.append(x[valid])
        Y_list.append(y[valid])
    if not X_list:
        return np.empty((0, len(feature_cols))), np.empty((0, len(TTXD_COLS)))
    return np.concatenate(X_list), np.concatenate(Y_list)


def compute_limits(scores, alpha=0.99):
    return {
        "p95": round(float(np.quantile(scores, 0.95)), 4),
        "p99": round(float(np.quantile(scores, alpha)), 4),
    }


def build_metadata(
    *, train_years, train_months, n_rows, elapsed, thresholds, config, description=""
):
    return {
        "detector_type": "mlp",
        "config": config,
        "train_years": train_years,
        "train_months": train_months,
        "train_stats": {
            "n_rows": int(n_rows),
            "train_time_s": round(elapsed, 1),
        },
        "thresholds": thresholds,
        "description": description,
    }


def train_and_register(years_months, model_id, description, force=False, max_epochs=100):
    X_list, Y_list = [], []
    for y, m in years_months:
        Xm, Ym = extract_s5_xy(read_dataframe(y, m))
        X_list.append(Xm)
        Y_list.append(Ym)
    X_all = np.concatenate(X_list)
    Y_all = np.concatenate(Y_list)

    if len(X_all) < 100:
        print(f"  跳过 {model_id}: 仅 {len(X_all)} 行")
        return None

    d = MLPDetector(max_epochs=max_epochs)
    t0 = time.time()
    d.fit(X_all, Y_all)
    elapsed = time.time() - t0

    train_scores = d.anomaly_score(X_all, Y_all)
    limits = compute_limits(train_scores)

    meta = build_metadata(
        train_years=[int(y) for y, _ in years_months],
        train_months=[int(m) for _, m in years_months],
        n_rows=len(X_all),
        elapsed=elapsed,
        thresholds=limits,
        config={
            "hidden": list(d.hidden),
            "dropout": d.dropout,
            "max_epochs": max_epochs,
            "patience": d.patience,
        },
        description=description,
    )

    mid = ModelRegistry.register(d, model_id=model_id, metadata=meta, force=force)
    print(f"  注册 {mid}: {len(X_all):,} 行, {elapsed:.0f}s, MSE P99={limits['p99']:.4f}")
    return mid


def main():
    YEAR = 2025
    print("=" * 60)
    print(f"批量训练 {YEAR} 年 MLP 模型")
    print("=" * 60)

    # 单月模型 (12 个)
    print(f"\n--- 单月模型 ---")
    for m in range(1, 13):
        mid = f"mlp_{YEAR}_{m:02d}"
        train_and_register(
            [(YEAR, m)],
            mid,
            f"MLP on {YEAR}-{m:02d} S5 steady data",
            force=True,
            max_epochs=80,
        )

    print(
        f"\n完成！已注册 {len(ModelRegistry.list_models(detector_type='mlp', year=YEAR))} 个模型。"
    )


if __name__ == "__main__":
    main()
