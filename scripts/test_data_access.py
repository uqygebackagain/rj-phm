"""
验证 data_sources.yaml → parquet 数据 → 绘图的完整链路

从 src.data_sources 读取传感器列名，取2025年6月数据绘图。
"""

import sys

import matplotlib.pyplot as plt
import pandas as pd

from src.data_sources import all_categories, data_path, get_columns, load

sys.stdout.reconfigure(encoding="utf-8")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

cfg = load()
categories = all_categories()
DATA_PATH = data_path(2025, 6)

# 每个分类挑 2 个传感器（从 YAML 自动取）
selection = {
    "combustion_pulse": get_columns("combustion_pulse")[:1]
    + get_columns("combustion_pulse")[11 * 10 + 5 : 11 * 10 + 6],
    "exhaust_thermocouple": get_columns("exhaust_thermocouple")[0:1]
    + get_columns("exhaust_thermocouple")[16:17],
    "core_parameters": get_columns("core_parameters")[0:2],
    "exhaust_temp_indices": get_columns("exhaust_temp_indices")[0:2],
    "temperature_spread": get_columns("temperature_spread")[0:2],
    "emissions": get_columns("emissions")[0:2],
}

print("=" * 60)
print("数据源验证测试")
print("=" * 60)
print(f"项目: {cfg['project']}")
print(f"机组: {cfg['units']['unit_2']['name']} ({cfg['units']['unit_2']['model']})")
print(f"数据路径: {DATA_PATH}")
print(f"传感器分类 ({len(categories)} 大类):")

for key, cat in categories.items():
    print(f"  {key}: {cat['count']} 个 - {cat['description']}")

all_selected = list({c for cols in selection.values() for c in cols})
print(f"\n选择 {len(all_selected)} 列: {all_selected}")
print(f"读取 {DATA_PATH}...")

df = pd.read_parquet(DATA_PATH, columns=all_selected)
print(f"成功! shape: {df.shape}")

step = 30
df_plot = df.iloc[::step, :]

n_cats = len(selection)
fig, axes = plt.subplots(n_cats, 1, figsize=(14, 2.2 * n_cats), sharex=True)
fig.suptitle("2025年6月 - 各分类传感器时间序列", fontsize=14, y=0.98)

for idx, (cat_key, cols) in enumerate(selection.items()):
    ax = axes[idx]
    cat_info = categories[cat_key]
    ax.set_title(f"{cat_key} ({cat_info['description']})", fontsize=10, loc="left")
    for col in cols:
        ax.plot(df_plot[col].values, label=col.split(".")[-1], lw=0.5)
    ax.legend(fontsize=7, loc="upper right")
    ax.set_ylabel(cat_key)

axes[-1].set_xlabel("采样点 (每点 ≈ 1 分钟，降采样 30:1)")
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("test_data_access.png", dpi=150)
print("图像已保存: test_data_access.png")
plt.show()
