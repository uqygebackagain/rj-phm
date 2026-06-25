"""批量训练 PCA 模型并注册到 ModelRegistry"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.data_sources import read_dataframe
from src.preprocessing.stage_boundaries import detect_cycles, get_stage
from src.models.pca import PCADetector
from src.models.registry import ModelRegistry

POWER_COL = "RJDCS.G2_DWATT"
TTXD_COLS = sorted(c for c in read_dataframe(2025, 1).columns if "TTXD1_" in c)


def extract_s5_data(df):
    """提取 S5 稳态温度数据。返回 (X, power) 元组。"""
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
        "t2_p95": round(float(np.quantile(t2, 0.95)), 4),
        "t2_p99": round(float(np.quantile(t2, alpha)), 4),
        "spe_p95": round(float(np.quantile(spe, 0.95)), 4),
        "spe_p99": round(float(np.quantile(spe, alpha)), 4),
    }


def build_metadata(
    *,
    detector_type="pca",
    train_years,
    train_months,
    n_rows,
    steady_pct,
    n_pcs,
    var_explained,
    config,
    thresholds,
    description="",
):
    return {
        "detector_type": detector_type,
        "config": config,
        "train_years": train_years,
        "train_months": train_months,
        "train_stats": {
            "n_rows": int(n_rows),
            "steady_pct": round(float(steady_pct), 1),
            "n_pcs": int(n_pcs),
            "var_explained": round(float(var_explained), 4),
        },
        "thresholds": thresholds,
        "description": description,
    }


def train_and_register(years_months, model_id, description, force=False):
    """加载指定月份数据 → 训练 PCA → 注册"""
    X_list, p_list = [], []
    for y, m in years_months:
        Xm, pm = extract_s5_data(read_dataframe(y, m))
        X_list.append(Xm)
        p_list.append(pm)
    X_all = np.concatenate(X_list)
    p_all = np.concatenate(p_list)

    n_rows = len(X_all)
    if n_rows < 100:
        print(f"  跳过 {model_id}: 仅 {n_rows} 行")
        return None

    d = PCADetector(n_components=0.95)
    d.fit(X_all)

    n_pcs = d.pca_.n_components_
    var_exp = d.pca_.explained_variance_ratio_.sum()

    train_t2 = d.anomaly_score(X_all)
    train_spe = d.residual(X_all)
    limits = compute_limits(train_t2, train_spe)

    # 稳态占比
    steady_pct = 100.0  # extract_s5_data 已只取 S5, 训练时全量是稳态的近似

    meta = build_metadata(
        train_years=[int(y) for y, _ in years_months],
        train_months=[int(m) for _, m in years_months],
        n_rows=n_rows,
        steady_pct=steady_pct,
        n_pcs=n_pcs,
        var_explained=var_exp,
        config={"n_components": 0.95, "ols_correction": True},
        thresholds=limits,
        description=description,
    )

    mid = ModelRegistry.register(d, model_id=model_id, metadata=meta, force=force)
    print(
        f"  注册 {mid}: {n_rows:,} 行, {n_pcs} PC, var={var_exp:.3f}, SPE P99={limits['spe_p99']:.3f}"
    )
    return mid


def main():
    YEAR = 2025
    print("=" * 60)
    print(f"批量训练 {YEAR} 年 PCA 模型")
    print("=" * 60)

    # 1. 单月模型 (12 个)
    print(f"\n--- 单月模型 ---")
    for m in range(1, 13):
        mid = f"pca_{YEAR}_{m:02d}"
        train_and_register(
            [(YEAR, m)],
            mid,
            f"PCA on {YEAR}-{m:02d} S5 steady data",
            force=True,
        )

    # 2. 季度模型 (4 个)
    print(f"\n--- 季度模型 ---")
    for q, months in enumerate([(1, 2, 3), (4, 5, 6), (7, 8, 9), (10, 11, 12)], 1):
        mid = f"pca_{YEAR}_Q{q}"
        train_and_register(
            [(YEAR, m) for m in months],
            mid,
            f"PCA on {YEAR} Q{q} S5 steady data",
            force=True,
        )

    # 3. 全年模型
    print(f"\n--- 全年模型 ---")
    train_and_register(
        [(YEAR, m) for m in range(1, 13)],
        f"pca_{YEAR}_full",
        f"PCA on {YEAR} full year S5 steady data",
        force=True,
    )

    # 4. 滚动 3 月模型 (Jan-Mar, Feb-Apr, ..., Oct-Dec)
    print(f"\n--- 滚动季度模型 ---")
    for start in range(1, 11):
        end = start + 2
        mid = f"pca_{YEAR}_{start:02d}_{end:02d}"
        train_and_register(
            [(YEAR, m) for m in range(start, end + 1)],
            mid,
            f"PCA on {YEAR}-{start:02d} to {YEAR}-{end:02d} S5 steady data",
            force=True,
        )

    print(
        f"\n完成！已注册 {len(ModelRegistry.list_models(detector_type='pca', year=YEAR))} 个模型。"
    )


if __name__ == "__main__":
    main()
