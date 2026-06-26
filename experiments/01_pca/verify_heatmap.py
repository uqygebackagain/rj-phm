"""验证滚动热力图结果的正确性。

对 Jan 和 Nov 模型做全面交叉验证：
1. 打印两个模型的 scaler 参数
2. 对所有12个月分别计算 SPE 超限率（使用训练集阈值）
3. 与 dashboard 中的 heatmap.json 数值对比
4. 验证不对称性是否真实
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path

from src.data_sources import read_dataframe
from src.models.pca import PCADetector
from src.models.registry import ModelRegistry
from src.preprocessing.stage_boundaries import detect_cycles, get_stage

RESULTS_DIR = Path("E:/rj_phm/reports/pca/dashboard")

MONTHS = list(range(1, 13))

POWER_COL = "RJDCS.G2_DWATT"
TTXD_COLS = sorted(c for c in read_dataframe(2025, 1).columns if "TTXD1_" in c)


def load_model(model_id: str) -> PCADetector:
    det, _meta = ModelRegistry.load(model_id)
    assert isinstance(det, PCADetector)
    return det


def extract_s5_data(df):
    """提取 S5 稳态温度数据。"""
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


def main():
    print("=" * 80)
    print("滚动热力图验证")
    print("=" * 80)

    # 1. 模型参数
    print("\n[1] 模型 Scaler 参数对比")
    print("-" * 60)
    for model_id in ["pca_2025_01", "pca_2025_11"]:
        model = load_model(model_id)
        scaler = model.scaler_
        print(f"\n  {model_id}:")
        print(f"    mean[:5]  = {scaler.mean_[:5].round(1)}")
        print(f"    scale[:5] = {scaler.scale_[:5].round(1)}")
        print(f"    PC1 var   = {model.pca_.explained_variance_ratio_[0]:.4f}")

    # 2. 加载所有月份数据
    print("\n[2] 加载各月数据...")
    month_data = {}
    for m in MONTHS:
        df = read_dataframe(2025, m)
        X, _ = extract_s5_data(df)
        month_data[m] = X
        print(f"  2025-{m:02d}: {X.shape[0]:,} 行")

    # 3. 关键：用训练集阈值交叉评分
    print("\n[3] 用训练集 P95 阈值交叉评分")
    print("-" * 80)

    jan_model = load_model("pca_2025_01")
    nov_model = load_model("pca_2025_11")

    # 计算训练集阈值
    X_jan_train = month_data[1]
    X_nov_train = month_data[11]

    jan_train_spe = jan_model.residual(X_jan_train)
    nov_train_spe = nov_model.residual(X_nov_train)

    jan_p95 = np.percentile(jan_train_spe, 95)
    nov_p95 = np.percentile(nov_train_spe, 95)
    jan_p99 = np.percentile(jan_train_spe, 99)
    nov_p99 = np.percentile(nov_train_spe, 99)

    print(f"  训练集 SPE 阈值:")
    print(f"    Jan: P95={jan_p95:.4f}, P99={jan_p99:.4f}")
    print(f"    Nov: P95={nov_p95:.4f}, P99={nov_p99:.4f}")

    # 用固定阈值交叉评分
    print(f"\n  {'测试月':>6s}  {'Jan→X':>8s}  {'Nov→X':>8s}  {'差异':>8s}")
    print("-" * 60)

    computed_jan_row = []
    computed_nov_row = []

    for m in MONTHS:
        X = month_data[m]
        if len(X) == 0:
            computed_jan_row.append(np.nan)
            computed_nov_row.append(np.nan)
            continue

        # Jan 模型：用 Jan 训练集的 P95 阈值
        spe_jan = jan_model.residual(X)
        rate_jan = float(np.mean(spe_jan > jan_p95) * 100)

        # Nov 模型：用 Nov 训练集的 P95 阈值
        spe_nov = nov_model.residual(X)
        rate_nov = float(np.mean(spe_nov > nov_p95) * 100)

        computed_jan_row.append(rate_jan)
        computed_nov_row.append(rate_nov)
        print(f"  {m:02d}:  {rate_jan:6.1f}%  {rate_nov:6.1f}%  {rate_jan - rate_nov:+6.1f}%")

    # 4. 与 heatmap.json 对比
    print("\n[4] 与 dashboard heatmap.json 对比")
    print("-" * 80)
    heatmap_path = RESULTS_DIR / "heatmap.json"
    if heatmap_path.exists():
        with open(heatmap_path, "r", encoding="utf-8") as f:
            hm_data = json.load(f)
        stored_jan_row = hm_data["p95"][0]
        stored_nov_row = hm_data["p95"][10]

        print(f"  Jan 行（训练月=Jan，测试月=1-12）:")
        print(f"  {'月份':>4s}  {'重计算':>8s}  {'JSON':>8s}  {'差异':>8s}  {'匹配':>6s}")
        for i, m in enumerate(MONTHS):
            new_val = computed_jan_row[i]
            stored_val = stored_jan_row[i]
            diff = new_val - stored_val
            match = "✓" if abs(diff) < 1.0 else "✗"
            print(f"  {m:02d}:  {new_val:6.1f}%  {stored_val:6.1f}%  {diff:+6.1f}%  {match}")

        print(f"\n  Nov 行（训练月=Nov，测试月=1-12）:")
        for i, m in enumerate(MONTHS):
            new_val = computed_nov_row[i]
            stored_val = stored_nov_row[i]
            diff = new_val - stored_val
            match = "✓" if abs(diff) < 1.0 else "✗"
            print(f"  {m:02d}:  {new_val:6.1f}%  {stored_val:6.1f}%  {diff:+6.1f}%  {match}")
    else:
        print("  heatmap.json 不存在")

    # 5. 不对称性：逐模型验证
    print("\n[5] 不对称性验证")
    print("-" * 80)
    for mid in ["pca_2025_01", "pca_2025_04", "pca_2025_07", "pca_2025_10", "pca_2025_11"]:
        model = load_model(mid)
        m_num = int(mid.split("_")[-1])
        X_train = month_data[m_num]
        if len(X_train) == 0:
            continue
        train_spe = model.residual(X_train)
        p95_thresh = np.percentile(train_spe, 95)

        rates = {}
        for m in MONTHS:
            X = month_data[m]
            if len(X) == 0:
                continue
            spe = model.residual(X)
            rates[m] = float(np.mean(spe > p95_thresh) * 100)

        row_str = "  ".join(f"{rates[m]:5.1f}" for m in MONTHS)
        print(f"  {mid} (P95={p95_thresh:.3f}): {row_str}")

    # 6. 查看 Nov 数据在 Jan scaler 下的表现
    print("\n[6] Nov 数据用 Jan scaler 转换后")
    print("-" * 80)
    scaler_jan = jan_model.scaler_
    scaler_nov = nov_model.scaler_

    X_nov = month_data[11]
    X_jan = month_data[1]

    if len(X_nov) > 0 and len(X_jan) > 0:
        # Nov 数据用 Jan scaler
        X_nov_in_jan = scaler_jan.transform(X_nov)
        X_jan_in_jan = scaler_jan.transform(X_jan)

        # Nov 数据用 Nov scaler
        X_nov_in_nov = scaler_nov.transform(X_nov)

        print(f"  Nov 数据原始 mean[:3]:      {X_nov.mean(axis=0)[:3].round(1)}")
        print(f"  Nov 数据 Jan-scaled mean[:3]: {X_nov_in_jan.mean(axis=0)[:3].round(3)}")
        print(f"  Nov 数据 Nov-scaled mean[:3]: {X_nov_in_nov.mean(axis=0)[:3].round(3)}")
        print(f"  Jan 数据 Jan-scaled mean[:3]: {X_jan_in_jan.mean(axis=0)[:3].round(3)}")

        print(f"\n  Nov 数据 Jan-scaled std[:3]:  {X_nov_in_jan.std(axis=0)[:3].round(3)}")
        print(f"  Nov 数据 Nov-scaled std[:3]:  {X_nov_in_nov.std(axis=0)[:3].round(3)}")
        print(f"  Jan 数据 Jan-scaled std[:3]:  {X_jan_in_jan.std(axis=0)[:3].round(3)}")

        # PCA 投影后
        scores_nov_in_jan = jan_model.pca_.transform(X_nov_in_jan)
        scores_nov_in_nov = nov_model.pca_.transform(X_nov_in_nov)

        recon_nov_in_jan = jan_model.pca_.inverse_transform(scores_nov_in_jan)
        recon_nov_in_nov = nov_model.pca_.inverse_transform(scores_nov_in_nov)

        spe_nov_in_jan = np.sum((X_nov_in_jan - recon_nov_in_jan) ** 2, axis=1)
        spe_nov_in_nov = np.sum((X_nov_in_nov - recon_nov_in_nov) ** 2, axis=1)

        print(
            f"\n  Nov→Jan model SPE: mean={spe_nov_in_jan.mean():.4f}, P95={np.percentile(spe_nov_in_jan, 95):.4f}"
        )
        print(
            f"  Nov→Nov model SPE: mean={spe_nov_in_nov.mean():.4f}, P95={np.percentile(spe_nov_in_nov, 95):.4f}"
        )

        # 用各自训练阈值
        jan_thresh = np.percentile(jan_train_spe, 95)
        nov_thresh = np.percentile(nov_train_spe, 95)
        print(
            f"\n  Nov 被 Jan 模型检出 (>P95={jan_thresh:.4f}): {np.mean(spe_nov_in_jan > jan_thresh) * 100:.1f}%"
        )
        print(
            f"  Nov 被 Nov 模型检出 (>P95={nov_thresh:.4f}): {np.mean(spe_nov_in_nov > nov_thresh) * 100:.1f}%"
        )

    print("\n" + "=" * 80)
    print("验证完成")
    print("=" * 80)


if __name__ == "__main__":
    main()
