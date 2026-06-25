"""2025年全年环境因素分析：环境温度（CTIM）和相对湿度（RHUM）"""

import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data_sources import read_dataframe

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures" / "ambient"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

# ── 1. 加载全年数据 ──────────────────────────────────────────────
ENV_COLS = ["RJDCS.G2_CTIM", "RJDCS.G2_RHUM"]
COL_ALIAS = {"RJDCS.G2_CTIM": "CTIM", "RJDCS.G2_RHUM": "RHUM"}

dfs = []
for m in range(1, 13):
    df = read_dataframe(2025, m, columns=ENV_COLS)
    df = df.rename(columns=COL_ALIAS)
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    dfs.append(df)

env = pd.concat(dfs).sort_index()
env_hourly = env.resample("h").mean()
env_daily = env.resample("D").agg({"CTIM": ["mean", "min", "max"], "RHUM": ["mean", "min", "max"]})
env_daily.columns = [f"{col}_{agg}" for col, agg in env_daily.columns]
env_daily["month"] = env_daily.index.month
env_daily["season"] = env_daily.index.month.map(
    {
        12: "冬",
        1: "冬",
        2: "冬",
        3: "春",
        4: "春",
        5: "春",
        6: "夏",
        7: "夏",
        8: "夏",
        9: "秋",
        10: "秋",
        11: "秋",
    }
)
env_hourly["month"] = env_hourly.index.month
env_hourly["hour"] = env_hourly.index.hour

# ── 月统计表 ────────────────────────────────────────────────────
monthly_stats = (
    env_daily.groupby("month")
    .agg(
        CTIM_mean=("CTIM_mean", "mean"),
        CTIM_min=("CTIM_min", "min"),
        CTIM_max=("CTIM_max", "max"),
        CTIM_std=("CTIM_mean", "std"),
        RHUM_mean=("RHUM_mean", "mean"),
        RHUM_min=("RHUM_min", "min"),
        RHUM_max=("RHUM_max", "max"),
        RHUM_std=("RHUM_mean", "std"),
    )
    .round(1)
)
monthly_stats.index = [f"{m}月" for m in monthly_stats.index]
monthly_stats.to_csv(OUTPUT_DIR / "monthly_stats_2025.csv")
print("月度统计:\n", monthly_stats)

# ── 2. Figure 1: 全年温度曲线 ──────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 4.5))
ax.plot(env_daily.index, env_daily["CTIM_mean"], color="#D32F2F", linewidth=0.8, label="日均温")
ax.fill_between(
    env_daily.index,
    env_daily["CTIM_min"],
    env_daily["CTIM_max"],
    alpha=0.15,
    color="#D32F2F",
    label="日极值范围",
)
ax.axhline(
    env_daily["CTIM_mean"].mean(),
    color="#888",
    ls="--",
    lw=0.6,
    label=f"年均 {env_daily['CTIM_mean'].mean():.1f}°C",
)
ax.set_ylabel("温度 (°C)")
ax.set_title("2025年 环境温度（压气机进口 CTIM）全年变化")
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%m月"))
ax.legend(ncol=3, fontsize=9)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "annual_curve_2025.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ── 3. Figure 2: 全年湿度曲线 ──────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 4.5))
ax.plot(env_daily.index, env_daily["RHUM_mean"], color="#1976D2", linewidth=0.8, label="日均湿度")
ax.fill_between(
    env_daily.index,
    env_daily["RHUM_min"],
    env_daily["RHUM_max"],
    alpha=0.15,
    color="#1976D2",
    label="日极值范围",
)
ax.axhline(
    env_daily["RHUM_mean"].mean(),
    color="#888",
    ls="--",
    lw=0.6,
    label=f"年均 {env_daily['RHUM_mean'].mean():.1f}%",
)
ax.set_ylabel("相对湿度 (%)")
ax.set_title("2025年 相对湿度（RHUM）全年变化")
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%m月"))
ax.legend(ncol=3, fontsize=9)
fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "humidity_annual_curve_2025.png", dpi=150, bbox_inches="tight", facecolor="white"
)
plt.close(fig)

# ── 4. Figure 3: 月度箱线图 ──────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
month_labels = [f"{m}月" for m in range(1, 13)]

ax1.boxplot(
    [env_hourly.loc[env_hourly["month"] == m, "CTIM"].dropna() for m in range(1, 13)],
    patch_artist=True,
    boxprops=dict(facecolor="#FFCDD2", color="#D32F2F"),
    medianprops=dict(color="#D32F2F", lw=2),
    whiskerprops=dict(color="#D32F2F"),
)
ax1.set_xticklabels(month_labels)
ax1.set_ylabel("温度 (°C)")
ax1.set_title("环境温度(CTIM) 月度分布")

ax2.boxplot(
    [env_hourly.loc[env_hourly["month"] == m, "RHUM"].dropna() for m in range(1, 13)],
    patch_artist=True,
    boxprops=dict(facecolor="#BBDEFB", color="#1976D2"),
    medianprops=dict(color="#1976D2", lw=2),
    whiskerprops=dict(color="#1976D2"),
)
ax2.set_xticklabels(month_labels)
ax2.set_ylabel("相对湿度 (%)")
ax2.set_title("湿度(RHUM) 月度分布")

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "monthly_boxplot_2025.png", dpi=150, bbox_inches="tight", facecolor="white"
)
plt.close(fig)

# ── 5. Figure 4: 温湿度散点（按月份着色） ─────────────────────
daily_sample = env_daily.reset_index().copy()
cmap = plt.cm.tab20

fig, ax = plt.subplots(figsize=(8, 6))
for m in range(1, 13):
    subset = daily_sample[daily_sample["month"] == m]
    ax.scatter(
        subset["CTIM_mean"],
        subset["RHUM_mean"],
        s=18,
        c=[cmap((m - 1) / 12)],
        label=f"{m}月",
        alpha=0.6,
        edgecolors="none",
    )

from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull

season_colors = {"春": "#4CAF50", "夏": "#F44336", "秋": "#FF9800", "冬": "#2196F3"}
for season, sc in season_colors.items():
    sdf = daily_sample[daily_sample["season"] == season][["CTIM_mean", "RHUM_mean"]].dropna().values
    if len(sdf) >= 3:
        hull = ConvexHull(sdf)
        verts = sdf[hull.vertices]
        poly = Polygon(
            verts, closed=True, alpha=0.08, facecolor=sc, edgecolor=sc, lw=1.2, label=f"{season}"
        )
        ax.add_patch(poly)

ax.set_xlabel("日均温度 (°C)")
ax.set_ylabel("日均相对湿度 (%)")
ax.set_title("2025年 温湿度散点（季节聚类）")
ax.legend(fontsize=8, ncol=4)
fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "temp_humidity_scatter_2025.png", dpi=150, bbox_inches="tight", facecolor="white"
)
plt.close(fig)

# ── 6. Figure 5: 昼夜温差热力图 ──────────────────────────────
pivot = env_hourly.pivot_table(index="month", columns="hour", values="CTIM", aggfunc="mean")
pivot.index = [f"{i}月" for i in range(1, 13)]

fig, ax = plt.subplots(figsize=(12, 5))
sns.heatmap(pivot, cmap="RdYlBu_r", ax=ax, cbar_kws={"label": "温度 (°C)"}, linewidths=0.3)
ax.set_xticklabels([f"{h}:00" for h in range(24)], rotation=0, fontsize=8)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
ax.set_xlabel("时刻")
ax.set_ylabel("月份")
ax.set_title("2025年 各月各时刻平均温度 (CTIM) 热力图")
fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "diurnal_heatmap_2025.png", dpi=150, bbox_inches="tight", facecolor="white"
)
plt.close(fig)

# ── 7. Figure 6: 温湿度 2D 核密度图 ────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
ctim_vals = env_hourly["CTIM"].dropna().values
rhum_vals = env_hourly["RHUM"].dropna().values

ax.hexbin(ctim_vals, rhum_vals, gridsize=40, cmap="Blues", mincnt=1, alpha=0.8)
plt.colorbar(ax.collections[0], ax=ax, label="样本数")

try:
    x_min, x_max = ctim_vals.min(), ctim_vals.max()
    y_min, y_max = rhum_vals.min(), rhum_vals.max()
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100), np.linspace(y_min, y_max, 100))
    positions = np.vstack([xx.ravel(), yy.ravel()])
    kernel = stats.gaussian_kde(np.vstack([ctim_vals, rhum_vals]))
    zz = kernel(positions).reshape(xx.shape)
    ax.contour(xx, yy, zz, levels=6, colors="gray", linewidths=0.6, alpha=0.6)
except np.linalg.LinAlgError:
    pass

ax.set_xlabel("温度 (°C)")
ax.set_ylabel("相对湿度 (%)")
ax.set_title("2025年 温湿度联合分布密度图")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "kde_density_2025.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)

print(f"\n✅ 所有图表保存至: {OUTPUT_DIR}")
print("生成文件:")
for p in sorted(OUTPUT_DIR.glob("*_2025.*")):
    print(f"  {p.name}")
