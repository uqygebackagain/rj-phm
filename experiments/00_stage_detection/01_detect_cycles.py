# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.2
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # S1-S5 阶段检测验证
#
# 在 2025 全年 + 2026 部分数据上运行 `detect_cycles`，验证：
# 1. 循环检测数量是否合理
# 2. 各阶段持续时间分布
# 3. 启停模式分析
# 4. 隐式循环 / 截断场景覆盖率

# %%
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

_REPORT_DIR = Path("reports")
_REPORT_DIR.mkdir(exist_ok=True)

from src.preprocessing.stage_boundaries import detect_cycles, get_stage, build_stage_table
from src.data_sources import available_periods, read_dataframe

# %% [markdown]
# ## 1. 数据范围

# %%
periods = available_periods()
print(f"可用数据期数: {len(periods)}")
for y, m in periods:
    print(f"  {y}-{m}")

# %% [markdown]
# ## 2. 逐月运行 detect_cycles

# %%
CORE_COLS = ["RJDCS.G2_TNH_v", "RJDCS.G2_DWATT", "RJDCS.G2_FQG", "RJDCS.G2_CSGV"]

all_cycles = []
monthly_stats = []

for y, m in periods:
    df = read_dataframe(int(y), int(m), columns=CORE_COLS)
    cycles = detect_cycles(df)
    total_rows = len(df)
    all_cycles.append((f"{y}-{m}", cycles))

    n_cycles = len(cycles)
    running_ratio = (df["RJDCS.G2_TNH_v"] >= 10).mean()
    monthly_stats.append(
        {
            "period": f"{y}-{m}",
            "total_rows": total_rows,
            "num_cycles": n_cycles,
            "running_ratio": running_ratio,
        }
    )

stats_df = pd.DataFrame(monthly_stats)
stats_df

# %% [markdown]
# ## 3. 全年统计汇总

# %%
total_cycles = sum(s["num_cycles"] for s in monthly_stats)
total_rows = sum(s["total_rows"] for s in monthly_stats)
print(f"数据总行数: {total_rows:,}")
print(f"全年检测循环数: {total_cycles}")
print(f"月均循环数: {total_cycles / len(monthly_stats):.1f}")
print()

# 分布
import matplotlib.ticker as ticker

fig, axes = plt.subplots(1, 3, figsize=(14, 4))

axes[0].bar(stats_df["period"], stats_df["num_cycles"])
axes[0].set_title("每月循环数")
axes[0].set_ylabel("循环数")
for label in axes[0].get_xticklabels():
    label.set_rotation(45)

axes[1].bar(stats_df["period"], stats_df["total_rows"] / 1e6)
axes[1].set_title("每月数据量")
axes[1].set_ylabel("行数 (百万)")
for label in axes[1].get_xticklabels():
    label.set_rotation(45)

axes[2].bar(stats_df["period"], stats_df["running_ratio"] * 100)
axes[2].set_title("每月运行占比")
axes[2].set_ylabel("运行时间占比 (%)")
for label in axes[2].get_xticklabels():
    label.set_rotation(45)

plt.tight_layout()
plt.savefig(_REPORT_DIR / "stage_detection_monthly_stats.png", dpi=120)

# %% [markdown]
# ## 4. 逐循环阶段详情

# %%
all_cycle_rows = []
for label, cycles in all_cycles:
    for cid, c in cycles.iterrows():
        row = {"period": label, "cycle": cid}
        for stg in ["S1", "S2", "S3", "S4", "S5"]:
            t0, t1 = get_stage(c, stg)
            dur = (t1 - t0).total_seconds() / 60 if t0 is not None else None
            row[f"{stg}_dur_min"] = dur
        t0, t1 = get_stage(c, "full")
        if t0 is not None:
            row["total_dur_h"] = (t1 - t0).total_seconds() / 3600
        for col in [
            "tg_on",
            "startup",
            "fire",
            "igv_bottom",
            "sync",
            "loaded",
            "unloaded",
            "shutdown",
            "tg_off",
        ]:
            row[col] = c[col]
        all_cycle_rows.append(row)

detail_df = pd.DataFrame(all_cycle_rows)
detail_df

# %% [markdown]
# ## 5. 阶段持续时间分布

# %%
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
stages = ["S1", "S2", "S3", "S4", "S5"]
titles = ["S1 盘车清吹", "S2 共同加速", "S3 独立加速", "S4 全速空载", "S5 负荷调整"]
for ax, stg, title in zip(axes.flat, stages, titles):
    data = detail_df[f"{stg}_dur_min"].dropna()
    ax.hist(data, bins=30, alpha=0.7)
    ax.set_title(f"{title}\n(n={len(data)}, 中位数={data.median():.1f}min)")
    ax.set_xlabel("持续时间 (min)")
    ax.set_ylabel("频次")

# 总运行时间分布
ax = axes.flat[5]
data = detail_df["total_dur_h"].dropna()
ax.hist(data, bins=30, alpha=0.7, color="green")
ax.set_title(f"总运行时长\n(n={len(data)}, 中位数={data.median():.1f}h)")
ax.set_xlabel("总时长 (h)")
ax.set_ylabel("频次")

plt.tight_layout()
plt.savefig(_REPORT_DIR / "stage_detection_duration_dist.png", dpi=120)

# %% [markdown]
# ## 6. 隐式循环 vs 显式循环

# %%
detail_df["is_implicit"] = detail_df["tg_on"].isna()
implicit_count = detail_df["is_implicit"].sum()
explicit_count = (~detail_df["is_implicit"]).sum()
print(f"显式循环（有启停配对）: {explicit_count}")
print(f"隐式循环（连续运行片段）: {implicit_count}")
print(f"隐式占比: {implicit_count / len(detail_df) * 100:.1f}%")

# %% [markdown]
# ## 7. 启停时间分布

# %%
startup_hours = detail_df["startup"].dropna().dt.hour
shutdown_hours = detail_df["shutdown"].dropna().dt.hour

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(startup_hours, bins=24, range=(0, 24), alpha=0.7)
axes[0].set_title(f"启动时刻分布 (n={len(startup_hours)})")
axes[0].set_xlabel("小时")
axes[0].set_ylabel("频次")
axes[1].hist(shutdown_hours, bins=24, range=(0, 24), alpha=0.7, color="orange")
axes[1].set_title(f"停机时刻分布 (n={len(shutdown_hours)})")
axes[1].set_xlabel("小时")
axes[1].set_ylabel("频次")
plt.tight_layout()
plt.savefig(_REPORT_DIR / "stage_detection_start_stop_dist.png", dpi=120)

# %% [markdown]
# ## 8. 结论

# %%
print("=" * 60)
print(f"P0 验证结果摘要")
print("=" * 60)
print(f"  数据范围: {len(periods)} 个月 ({', '.join(f'{y}-{m}' for y, m in periods)})")
print(f"  总循环数: {total_cycles}")
print(f"  平均月循环数: {total_cycles / len(monthly_stats):.1f}")
print(
    f"  显式循环: {explicit_count} ({explicit_count / (explicit_count + implicit_count) * 100:.0f}%)"
)
print(
    f"  隐式循环: {implicit_count} ({implicit_count / (explicit_count + implicit_count) * 100:.0f}%)"
)
print()
print("阶段中位数时间:")
for stg, title in zip(stages, titles):
    d = detail_df[f"{stg}_dur_min"].dropna()
    print(f"  {title}: {d.median():.1f} min (n={len(d)})")
d = detail_df["total_dur_h"].dropna()
print(f"  总运行: {d.median():.1f} h (n={len(d)})")

# %% [markdown]
# ## 9. 工况条件筛选效果（conditions.yaml）

# %%
from src.preprocessing.conditions import list_conditions, filter_by_condition, summarize_condition

# 只跑 2025 年
cond_summaries = []
for y, m in periods:
    if y != "2025":
        continue
    df = read_dataframe(int(y), int(m))
    for cond_name in list_conditions():
        s = summarize_condition(df, cond_name)
        s["period"] = f"{y}-{m}"
        cond_summaries.append(s)

cond_df = pd.DataFrame(cond_summaries)

print("=" * 80)
print("各工况条件 — 2025 年逐月保留比例")
print("=" * 80)

pivot = cond_df.pivot_table(
    index="condition", columns="period", values="keep_ratio", aggfunc="first"
)
# 添加年均列
pivot["全年平均"] = pivot.mean(axis=1)
pivot = pivot.sort_values("全年平均", ascending=False)
print(pivot.to_string(float_format=lambda x: f"{x * 100:.1f}%"))

# %% [markdown]
# ## 10. high_load 条件详细分析（DWATT ≥ 200 MW, S5 段）

# %%
high_load_rows = []
for y, m in periods:
    if y != "2025":
        continue
    df = read_dataframe(int(y), int(m))
    s = summarize_condition(df, "high_load")
    high_load_rows.append(s)

hl_df = pd.DataFrame(high_load_rows)
print("high_load 月均统计:")
print(f"  平均保留行数: {hl_df['kept_rows'].mean():,.0f}")
print(f"  平均保留比例: {hl_df['keep_ratio'].mean() * 100:.1f}%")
print(f"  月功率范围: {hl_df['power_min'].min():.0f}~{hl_df['power_max'].max():.0f} MW")

# %% [markdown]
# ## 11. 多月经读完 + 循环分割（load_periods + cycle_split）

# %%
from src.preprocessing.conditions import load_periods
from src.preprocessing.splitter import cycle_split, split_summary

periods_2025 = [(2025, m) for m in range(1, 13)]
full = load_periods(periods_2025, "high_load", annotate=True)
print(f"high_load 总量: {len(full):,} 行, {full['_cycle_id'].nunique()} 循环")

# 按循环分割（70% 训练 / 15% 验证 / 15% 测试，零泄露）
r = cycle_split(full, ratios=(0.7, 0.15, 0.15))
print("\ncycle_split(ratios=(0.7, 0.15, 0.15)):")
split_summary(r)

train_ids = set(r["train"]["_cycle_id"].unique())
val_ids = set(r["val"]["_cycle_id"].unique())
test_ids = set(r["test"]["_cycle_id"].unique())
leak = train_ids & val_ids | train_ids & test_ids | val_ids & test_ids
print(f"\n泄露检查: {'通过 ✓' if not leak else f'泄露! {leak}'}")
print(f"训练: {len(train_ids)} 循环, 验证: {len(val_ids)} 循环, 测试: {len(test_ids)} 循环")
