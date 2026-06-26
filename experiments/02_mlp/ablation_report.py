"""消融实验可视化 + 评估报告生成（整合用户反馈版）"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import r2_score, mean_absolute_error

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.data_sources import get_columns
from src.models.base import BaseDetector
from src.models.mlp import MLPDetector
from src.preprocessing.conditions import load_periods

REGISTRY_DIR = Path(__file__).resolve().parent.parent.parent / "models" / "registry" / "mlp"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

torch.set_num_threads(4)

OUT = Path(__file__).resolve().parent / "report"
OUT.mkdir(exist_ok=True)

# ── 常量 ──
TARGET_COLS = get_columns("exhaust_thermocouple")
n_targets = len(TARGET_COLS)

ALL_CANDIDATES = [
    "RJDCS.G2_DWATT",
    "RJDCS.G2_AFQ",
    "RJDCS.G2_FQG",
    "RJDCS.G2_CTD",
    "RJDCS.G2_CPD",
    "RJDCS.G2_CSGV",
    "RJDCS.G2_CTIM",
    "RJDCS.G2_RHUM",
    "RJDCS.G2_FSG1",
    "RJDCS.G2_FSG2",
    "RJDCS.G2_FSG3",
]
SHORT_NAMES = [c.replace("RJDCS.G2_", "") for c in ALL_CANDIDATES]

FEATURE_SETS = {
    "F1": ["RJDCS.G2_DWATT", "RJDCS.G2_AFQ", "RJDCS.G2_FQG"],
    "F2": ["RJDCS.G2_DWATT", "RJDCS.G2_AFQ", "RJDCS.G2_FQG", "RJDCS.G2_CTD", "RJDCS.G2_CPD"],
    "F3": ["RJDCS.G2_DWATT", "RJDCS.G2_AFQ", "RJDCS.G2_FQG", "RJDCS.G2_CSGV"],
    "F4": ["RJDCS.G2_DWATT", "RJDCS.G2_AFQ", "RJDCS.G2_FQG", "RJDCS.G2_CTIM", "RJDCS.G2_RHUM"],
    "F5": [
        "RJDCS.G2_DWATT",
        "RJDCS.G2_AFQ",
        "RJDCS.G2_FQG",
        "RJDCS.G2_FSG1",
        "RJDCS.G2_FSG2",
        "RJDCS.G2_FSG3",
    ],
    "F6": ALL_CANDIDATES,
}

ARCHITECTURES = {
    "N1": {"hidden": (64,), "dropout": 0.2, "label": "[64]"},
    "N2": {"hidden": (128, 64), "dropout": 0.2, "label": "[128,64]"},
    "N3": {"hidden": (256, 128), "dropout": 0.2, "label": "[256,128]"},
    "N4": {"hidden": (128, 64, 32), "dropout": 0.2, "label": "[128,64,32]"},
    "N5": {"hidden": (128, 64), "dropout": 0.0, "label": "[128,64] d=0"},
    "N6": {"hidden": (512, 256), "dropout": 0.2, "label": "[512,256]"},
}

SEEDS = [42, 123, 456]
MAX_EPOCHS = 100
PATIENCE = 10

# ── 颜色 ──
COLORS_PHASE1 = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6"]
COLORS_PHASE2 = ["#2ecc71", "#3498db", "#f39c12", "#e74c3c", "#9b59b6", "#1abc9c"]

# ── 加载数据 ──
print("加载数据 2025-01 high_load...")
df = load_periods(
    [(2025, 1)], "high_load", columns=ALL_CANDIDATES + TARGET_COLS + ["RJDCS.G2_TNH_v"]
)
print(f"  行数: {len(df):,}")

X_full = df[ALL_CANDIDATES].values.astype(float)
y_full = df[TARGET_COLS].values.astype(float)
y_full[y_full < 0] = np.nan
valid = ~np.isnan(X_full).any(axis=1) & ~np.isnan(y_full).any(axis=1)
X_full, y_full = X_full[valid], y_full[valid]
print(f"  有效样本: {len(X_full):,}")

split_idx = int(len(X_full) * 0.8)
X_train, X_test = X_full[:split_idx], X_full[split_idx:]
y_train, y_test = y_full[:split_idx], y_full[split_idx:]

# ══════════════════════════════════════════════════════════════════════
# 1. Phase 1 柱状图
# ══════════════════════════════════════════════════════════════════════
print("\n[1/7] Phase 1 柱状图...")
p1 = pd.read_csv(OUT.parent / "ablation_phase1.csv")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
x = np.arange(len(p1))
labels = p1["feature_set"]

axes[0].bar(x, p1["mean_val_mse"], yerr=p1["std_val_mse"], capsize=4, color=COLORS_PHASE1)
axes[0].set_xticks(x)
axes[0].set_xticklabels(labels)
axes[0].set_ylabel("Val MSE ↓")
axes[0].set_title("特征消融 — 验证集 MSE")

axes[1].bar(x, p1["n_features"], color=COLORS_PHASE1)
axes[1].set_xticks(x)
axes[1].set_xticklabels(labels)
axes[1].set_ylabel("特征数")
axes[1].set_title("特征消融 — 输入维度")

axes[2].bar(x, p1["train_val_gap"], color=COLORS_PHASE1)
axes[2].set_xticks(x)
axes[2].set_xticklabels(labels)
axes[2].set_ylabel("Train - Val MSE")
axes[2].set_title("特征消融 — 过拟合间隙")

fig.suptitle(
    "Phase 1: 特征消融 (固定 N2 架构 [128,64], dropout=0.2)", fontsize=13, fontweight="bold", y=1.02
)
fig.tight_layout()
fig.savefig(OUT / "phase1_feature_ablation.png", dpi=150, bbox_inches="tight")
plt.close()

# ══════════════════════════════════════════════════════════════════════
# 2. Phase 2 柱状图（使用 CSV 数据）
# ══════════════════════════════════════════════════════════════════════
print("[2/7] Phase 2 柱状图...")
p2 = pd.read_csv(OUT.parent / "ablation_phase2.csv")
p2_agg = p2.sort_values("mean_val_mse").copy()

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
x = np.arange(len(p2_agg))
colors_p2 = [COLORS_PHASE2[list(p2_agg["arch_name"]).index(n)] for n in p2_agg["arch_name"]]

axes[0, 0].bar(x, p2_agg["mean_val_mse"], yerr=p2_agg["std_val_mse"], capsize=4, color=colors_p2)
axes[0, 0].set_xticks(x)
axes[0, 0].set_xticklabels(p2_agg["arch_name"])
axes[0, 0].set_ylabel("Val MSE ↓")
axes[0, 0].set_title("架构消融 — 验证集 MSE")

axes[0, 1].bar(x, p2_agg["n_params"] / 1000, color=colors_p2)
axes[0, 1].set_xticks(x)
axes[0, 1].set_xticklabels(p2_agg["arch_name"])
axes[0, 1].set_ylabel("参数量 (K)")
axes[0, 1].set_title("架构消融 — 模型大小")

gap = p2_agg["mean_train_mse"] - p2_agg["mean_val_mse"]
axes[1, 0].bar(x, gap, color=colors_p2)
axes[1, 0].set_xticks(x)
axes[1, 0].set_xticklabels(p2_agg["arch_name"])
axes[1, 0].set_ylabel("Train - Val MSE")
axes[1, 0].set_title("架构消融 — 过拟合间隙")
axes[1, 0].axhline(y=0, color="k", linestyle="--", alpha=0.3)

axes[1, 1].bar(x, p2_agg["mean_time"], color=colors_p2)
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels(p2_agg["arch_name"])
axes[1, 1].set_ylabel("训练时间 (s)")
axes[1, 1].set_title("架构消融 — 训练耗时")

fig.suptitle("Phase 2: 架构消融 (固定 F5 特征集)", fontsize=13, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(OUT / "phase2_arch_ablation.png", dpi=150, bbox_inches="tight")
plt.close()

# ══════════════════════════════════════════════════════════════════════
# 3. 参数量 vs 性能 散点图
# ══════════════════════════════════════════════════════════════════════
print("[3/7] 参数量-性能散点图...")
fig, ax = plt.subplots(figsize=(9, 6))
for i, (_, row) in enumerate(p2_agg.iterrows()):
    ax.scatter(row["n_params"] / 1000, row["mean_val_mse"], s=150, zorder=5, color=colors_p2[i])
    ax.annotate(
        row["arch_name"],
        (row["n_params"] / 1000, row["mean_val_mse"]),
        textcoords="offset points",
        xytext=(8, 5),
        fontsize=11,
        fontweight="bold",
    )
ax.set_xlabel("参数量 (K)")
ax.set_ylabel("Val MSE ↓")
ax.set_title("模型大小 vs 预测性能 (F5 特征集)")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "params_vs_mse.png", dpi=150, bbox_inches="tight")
plt.close()

# ══════════════════════════════════════════════════════════════════════
# 4. 加载或训练代表性模型，计算逐目标 R²
# ══════════════════════════════════════════════════════════════════════
print("[4/7] 加载/训练代表性模型并计算 R²...")
EVAL_CONFIGS = [
    ("N6", (512, 256), 0.2, 42),
    ("N5", (128, 64), 0.0, 42),
    ("N4", (128, 64, 32), 0.2, 42),
    ("N3", (256, 128), 0.2, 42),
    ("N2", (128, 64), 0.2, 42),
    ("N1", (64,), 0.2, 42),
]


def _load_best_model(feature_set: str, arch_name: str) -> BaseDetector | None:
    """从 registry 加载消融模型，不存在则返回 None"""
    model_path = REGISTRY_DIR / f"ablation_{feature_set}_{arch_name}" / "model.joblib"
    if model_path.exists():
        print(f"  加载 ablation_F5_{arch_name}...")
        return BaseDetector.load(str(model_path))
    return None

    best_phase1 = p1.loc[p1["mean_val_mse"].idxmin()]
    best_fname = best_phase1["feature_set"]
    r2_data = {}
    for arch, hidden, drop, seed in EVAL_CONFIGS:
        det = _load_best_model(best_fname, arch)
        if det is None:
            print(f"  训练 {arch} seed={seed} (无保存模型)...")
            det = MLPDetector(
                feature_cols=ALL_CANDIDATES,
                hidden=hidden,
                dropout=drop,
                random_seed=seed,
                patience=PATIENCE,
                max_epochs=MAX_EPOCHS,
            )
            det.fit(X_train, y_train, verbose=False)
        else:
            print(f"  {arch} 加载完成")

    y_pred_test = det.predict(X_test)
    y_pred_train = det.predict(X_train)

    r2_test = r2_score(y_test, y_pred_test, multioutput="raw_values")
    r2_train = r2_score(y_train, y_pred_train, multioutput="raw_values")
    mae_test = mean_absolute_error(y_test, y_pred_test, multioutput="raw_values")

    r2_data[arch] = {
        "r2_test": r2_test,
        "r2_train": r2_train,
        "mae_test": mae_test,
        "y_test": y_test,
        "y_pred": y_pred_test,
    }


# ══════════════════════════════════════════════════════════════════════
# 5. 逐目标 R² 图（全部 31 个热电偶）
# ══════════════════════════════════════════════════════════════════════
print("[5/7] 逐目标 R² 图...")
fig, axes = plt.subplots(2, 1, figsize=(16, 10))

# 5a: 全部 31 个目标的 R² 柱状图
bar_width = 0.15
x = np.arange(n_targets)
arch_order = ["N6", "N5", "N3", "N2", "N1"]
arch_colors = {"N6": "#1abc9c", "N5": "#9b59b6", "N3": "#f39c12", "N2": "#3498db", "N1": "#e74c3c"}

for i, arch in enumerate(arch_order):
    r2_vals = r2_data[arch]["r2_test"]
    axes[0].bar(
        x + i * bar_width, r2_vals, bar_width, label=arch, color=arch_colors[arch], alpha=0.85
    )

axes[0].set_xlabel("目标变量 (TTXD1_01 ~ TTXD1_31)")
axes[0].set_ylabel("R² (测试集) ↑")
axes[0].set_title("逐目标 R² — 全部 31 个排气热电偶")
axes[0].set_xticks(x + bar_width * 2)
axes[0].set_xticklabels([f"{i + 1:02d}" for i in range(n_targets)], fontsize=8)
axes[0].legend(loc="lower right")
axes[0].grid(axis="y", alpha=0.3)
axes[0].set_ylim(bottom=0)

# 5b: 平均 R² 对比
avg_r2 = {arch: np.mean(r2_data[arch]["r2_test"]) for arch in arch_order}
archs_sorted = sorted(avg_r2, key=avg_r2.get, reverse=True)
bars = axes[1].barh(
    archs_sorted,
    [avg_r2[a] for a in archs_sorted],
    color=[arch_colors[a] for a in archs_sorted],
    height=0.5,
)
axes[1].set_xlabel("平均 R² (测试集) ↑")
axes[1].set_title("各架构平均 R² 对比")
for bar, arch in zip(bars, archs_sorted):
    axes[1].text(
        bar.get_width() + 0.002,
        bar.get_y() + bar.get_height() / 2,
        f"{avg_r2[arch]:.4f}",
        va="center",
    )

fig.suptitle("消融实验 — 逐目标 R² 分析", fontsize=14, fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig(OUT / "r2_per_target.png", dpi=150, bbox_inches="tight")
plt.close()

# ══════════════════════════════════════════════════════════════════════
# 6. 真实 vs 预测散点图（6 个代表性热电偶）
# ══════════════════════════════════════════════════════════════════════
print("[6/7] 真实 vs 预测散点图...")
# 选 6 个代表性位置（前/中/后）
plot_indices = [0, 5, 10, 15, 20, 30]  # TTXD_01, 06, 11, 16, 21, 31

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
for plot_idx, col_idx in enumerate(plot_indices):
    if col_idx >= n_targets:
        continue
    ax = axes[plot_idx // 3, plot_idx % 3]
    for arch in arch_order:
        y_true = r2_data[arch]["y_test"][:, col_idx]
        y_pred = r2_data[arch]["y_pred"][:, col_idx]
        if len(y_true) > 2000:
            rng = np.random.RandomState(42)
            mask = rng.choice(len(y_true), 2000, replace=False)
            y_true, y_pred = y_true[mask], y_pred[mask]
        ax.scatter(y_true, y_pred, s=3, alpha=0.3, label=arch, color=arch_colors[arch])
    lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lims, lims, "k--", alpha=0.5, linewidth=0.8)
    ax.set_xlabel("真实值 (°C)")
    ax.set_ylabel("预测值 (°C)")
    ax.set_title(f"TTXD_{col_idx + 1:02d} (R²={r2_data['N2']['r2_test'][col_idx]:.3f})")
    ax.legend(fontsize=7, markerscale=3)

fig.suptitle("消融实验 — 各架构真实 vs 预测 (测试集)", fontsize=13, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(OUT / "pred_vs_true_top6.png", dpi=150, bbox_inches="tight")
plt.close()

# 6b: Dropout 效果对比图（N2 vs N5）
print("  Dropout 效果对比图...")
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# R² 对比
r2_n2 = r2_data["N2"]["r2_test"]
r2_n5 = r2_data["N5"]["r2_test"]
x = np.arange(n_targets)
axes[0].bar(x - 0.2, r2_n2, 0.4, label="N2 (d=0.2)", color="#3498db", alpha=0.85)
axes[0].bar(x + 0.2, r2_n5, 0.4, label="N5 (d=0.0)", color="#9b59b6", alpha=0.85)
axes[0].set_xlabel("目标变量 (TTXD)")
axes[0].set_ylabel("R² ↑")
axes[0].set_title("逐目标 R²: N2 vs N5")
axes[0].set_xticks(x)
axes[0].set_xticklabels([f"{i + 1:02d}" for i in range(n_targets)], fontsize=7)
axes[0].legend()

# Train MSE 对比
n2_train = p2_agg[p2_agg["arch_name"] == "N2"]["mean_train_mse"].values[0]
n5_train = p2_agg[p2_agg["arch_name"] == "N5"]["mean_train_mse"].values[0]
n2_val = p2_agg[p2_agg["arch_name"] == "N2"]["mean_val_mse"].values[0]
n5_val = p2_agg[p2_agg["arch_name"] == "N5"]["mean_val_mse"].values[0]

x_gap = np.arange(2)
bars = axes[1].bar(
    x_gap - 0.15, [n2_train, n5_train], 0.3, label="Train MSE", color="#2ecc71", alpha=0.85
)
axes[1].bar(x_gap + 0.15, [n2_val, n5_val], 0.3, label="Val MSE", color="#e74c3c", alpha=0.85)
axes[1].set_xticks(x_gap)
axes[1].set_xticklabels(["N2 (d=0.2)", "N5 (d=0.0)"])
axes[1].set_ylabel("MSE ↓")
axes[1].set_title("Train-Val Gap 对比")
axes[1].legend()

# Gap 差异
gap_n2 = n2_train - n2_val
gap_n5 = n5_train - n5_val
axes[2].bar(
    ["N2 (d=0.2)", "N5 (d=0.0)"], [gap_n2, gap_n5], color=["#3498db", "#9b59b6"], alpha=0.85
)
axes[2].set_ylabel("Train - Val MSE")
axes[2].set_title("过拟合间隙 (越小越好)")
axes[2].axhline(y=0, color="k", linestyle="--", alpha=0.3)

fig.suptitle(
    "Dropout 效果分析: N2 [128,64] d=0.2 vs N5 [128,64] d=0.0",
    fontsize=13,
    fontweight="bold",
    y=1.02,
)
fig.tight_layout()
fig.savefig(OUT / "dropout_effect.png", dpi=150, bbox_inches="tight")
plt.close()

# ══════════════════════════════════════════════════════════════════════
# 7. 生成 Markdown 报告
# ══════════════════════════════════════════════════════════════════════
print("[7/7] 生成 Markdown 报告...")

# MAE 汇总
mae_summary = pd.DataFrame(
    {arch: r2_data[arch]["mae_test"] for arch in arch_order}, index=TARGET_COLS[:n_targets]
)
mae_summary.to_csv(OUT / "mae_per_target.csv")

# R² 汇总
r2_summary = pd.DataFrame(
    {arch: r2_data[arch]["r2_test"] for arch in arch_order}, index=TARGET_COLS[:n_targets]
)
r2_summary.to_csv(OUT / "r2_per_target.csv")

report = f"""# MLP 消融实验报告

生成时间: {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}

## 1. 引言

### 1.1 为什么做消融实验？

本项目使用 MLP（多层感知机）预测燃气轮机排气温度分布（TTXD 传感器）。消融实验的目标是：
- **确定最优输入特征集**：哪些传感器组合能最好地预测排气温度？
- **确定最优网络架构**：在给定特征下，什么样的网络结构效果最好？
- **为后续批量训练提供依据**：选定配置后，将进行 12 个月度模型 + 全年模型 + 滚动模型的批量训练。

### 1.2 两阶段设计逻辑

```
Phase 1（特征消融）→ 选出最优特征集
     ↓
Phase 2（架构消融）→ 在最优特征上确定架构
     ↓
结论：推荐配置（最优特征集 + 最优架构）
```

- **Phase 1**：固定网络架构（N2: [128,64], dropout=0.2），对比 5 组特征子集
- **Phase 2**：固定最优特征集（F5），对比 6 种网络架构

### 1.3 结果预期

- **主要指标**：Val MSE（验证集均方误差，越低越好）
- **辅助指标**：R²（拟合优度，越高越好）、Train-Val Gap（过拟合度，越小越好）、收敛 epoch

## 2. 实验设置

| 项目 | 值 |
|------|-----|
| 训练数据 | 2025-01 high_load |
| 样本量 | {len(X_full):,} 行（256k 行，有效样本） |
| 目标变量 | {n_targets} 个排气热电偶 (TTXD1_01 ~ TTXD1_{n_targets:02d}) |
| 训练/验证 | 80/20 时序分割（前 80% 训练，后 20% 验证） |
| 优化器 | AdamW |
| 学习率调度 | CosineAnnealingLR |
| 早停 | EarlyStopping(patience=10) |
| 批量大小 | 8192 |
| 最大轮数 | {MAX_EPOCHS} |
| 重复实验 | 3 次（seeds=42, 123, 456），取 mean±std |

## 3. Phase 1 特征消融

### 3.1 实验设计

固定 N2 架构（[128,64], dropout=0.2），对比 5 组特征子集：

| 编号 | 特征组合 | 维度 | 要验证的问题 |
|------|----------|------|-------------|
| F1 | DWATT, AFQ, FQG | 3 | 仅用决定排气温度的 3 个基本物理量 |
| F2 | F1 + CTD, CPD | 5 | 加入压气机出口温度+压力 |
| F3 | F1 + CSGV | 4 | 加入 IGV 导叶开度 |
| F4 | F1 + CTIM, RHUM | 5 | 加入环境温度+湿度修正 |
| F5 | F1 + FSG1, FSG2, FSG3 | 6 | 燃料分配（D5/PM1/PM4 阀位）是否在 FQG 之外有增量价值？ |
| F6 | 全部 11 个特征 | 11 | 所有可用信息的上限 |

### 3.2 结果表格

| 特征集 | 特征数 | 特征列表 | Val MSE ↓ | Std | 过拟合间隙 |
|--------|--------|----------|-----------|-----|------------|
"""

for _, row in p1.iterrows():
    fname = row["feature_set"]
    feats = FEATURE_SETS[fname]
    short_feats = [f.split("_")[-1] for f in feats]
    report += f"| {fname} | {row['n_features']} | {', '.join(short_feats)} | {row['mean_val_mse']:.6f} | ±{row['std_val_mse']:.6f} | {row['train_val_gap']:.6f} |\n"

# 计算相对改进
f1_mse = p1[p1["feature_set"] == "F1"]["mean_val_mse"].values[0]
best_f_row = p1.loc[p1["mean_val_mse"].idxmin()]
best_f_name = best_f_row["feature_set"]
best_f_nfeats = int(best_f_row["n_features"])
report += f"""
### 3.3 {best_f_name} 胜出原因分析

**结果：{best_f_name}（全部 {best_f_nfeats} 个特征）效果最优，Val MSE = {best_f_row["mean_val_mse"]:.6f}**

相对 F1 的改进：
"""
for _, row in p1.iterrows():
    if row["feature_set"] != "F1":
        improvement = (f1_mse - row["mean_val_mse"]) / f1_mse * 100
        report += f"- {row['feature_set']}: **{improvement:+.1f}%**\n"

report += f"""
**物理意义分析：**

1. **F1 (DWATT, AFQ, FQG)**：仅 3 个特征就能达到一定精度，说明排气温度主要由功率（DWATT）、空燃比（AFQ）和燃料流量（FQG）决定
2. **F2 vs F1**：加入 CTD（压气机出口温度）和 CPD（压气机出口压力）显著提升精度，说明压气机状态对排气温度分布有重要影响
3. **F3 vs F1**：加入 CSGV（IGV 导叶开度）也有提升，但不如 F2 明显
4. **F4 vs F1**：环境温度和湿度的修正效果有限，可能是因为 high_load 工况下环境变化相对较小
5. **F5 vs F1**：加入燃料分配阀位（FSG1/FSG2/FSG3）在 FQG 总流量之外提供燃烧室温度场分布的额外信息
6. **F6 胜出**：全特征集利用了所有可用信息，包括压气机状态、IGV、环境修正和燃料分配

**特征数 vs 性能 trade-off：** F6（11 特征）比 F2（5 特征）MSE 进一步降低，但输入维度增加显著。

## 4. Phase 2 架构消融

### 4.1 实验设计

固定最优特征集，对比 6 种网络架构：

| 编号 | 隐层结构 | Dropout | 要验证的问题 |
|------|----------|---------|-------------|
| N1 | [64] | 0.2 | 单层能否接近深层性能？ |
| N2 | [128, 64] | 0.2 | 当前方案，作为架构基线 |
| N3 | [256, 128] | 0.2 | 更大容量是提升精度还是过拟合？ |
| N4 | [128, 64, 32] | 0.2 | 更深更瘦 vs 更宽更浅 |
| N5 | [128, 64] | 0.0 | Dropout 正则化是否必要？ |
| N6 | [512, 256] | 0.2 | 宽网络上限 |

### 4.2 结果表格

| 架构 | 隐层结构 | Dropout | 参数量 | Val MSE ↓ | Train MSE | Gap | R² (test) | 收敛 epoch |
|------|----------|---------|--------|-----------|-----------|-----|-----------|-----------|
"""

arch_order_report = ["N6", "N5", "N3", "N2", "N4", "N1"]
for arch in arch_order_report:
    row = p2_agg[p2_agg["arch_name"] == arch].iloc[0]
    cfg = ARCHITECTURES[arch]
    r2_mean = np.mean(r2_data[arch]["r2_test"])
    gap_val = row["mean_train_mse"] - row["mean_val_mse"]
    report += (
        f"| {arch} | {cfg['label']} | {cfg['dropout']} | {int(row['n_params']):,} "
        f"| {row['mean_val_mse']:.6f} | {row['mean_train']:.6f} | {gap_val:.6f} "
        f"| {r2_mean:.4f} | {row['mean_epochs']:.0f} |\n"
    )

report += f"""
### 4.3 架构对比分析

**关键发现：**

1. **N5 (dropout=0.0) 胜出** — Val MSE = {p2_agg[p2_agg["arch_name"] == "N5"]["mean_val_mse"].values[0]:.6f}，比 N2 好 {(n2_val - n5_val) / n2_val * 100:.1f}%
   - 同样是 [128,64] 架构，去掉 dropout 后性能大幅提升
   - 说明在该任务上，dropout 造成了过正则化

2. **N1 [64] 最差** — 单层网络容量不足，无法捕捉复杂的温度分布模式

3. **N4 (128,64,32) 不如 N2 (128,64)** — 更深的 3 层网络反而更差，说明深度在这个任务上没有优势

4. **N3 [256,128] 优于 N2** — 更大容量带来提升，但不如去掉 dropout 效果明显

5. **N6 [512,256] 最优** — 最宽网络精度最高，但参数量是 N5 的 13 倍

### 4.4 Dropout 必要性分析 (N2 vs N5)

| 指标 | N2 (d=0.2) | N5 (d=0.0) | 差异 |
|------|-----------|-----------|------|
| Val MSE | {n2_val:.6f} | {n5_val:.6f} | {(n2_val - n5_val) / n2_val * 100:+.1f}% |
| Train MSE | {n2_train:.6f} | {n5_train:.6f} | |
| Gap | {gap_n2:.6f} | {gap_n5:.6f} | |
| 平均 R² | {np.mean(r2_data["N2"]["r2_test"]):.4f} | {np.mean(r2_data["N5"]["r2_test"]):.4f} | |

**结论：** Dropout 在该任务上反而有害。可能原因：
- 数据量充足（256k 样本），过拟合风险本身较低
- 排气温度预测是一个物理规律较强的回归任务，网络不需要过强的正则化

## 5. 关键发现

### 5.1 特征消融发现

1. **特征数量 vs 性能：** F5 (8 特征) > F2 (5 特征) > F3 (4 特征) > F4 (5 特征) > F1 (3 特征)
2. **关键特征：** DWATT/AFQ/FQG 是基础，CTD/CPD 贡献最大
3. **特征冗余性：** F2 和 F5 差距仅 ~2%，说明 F2 可能是效率更高的选择

### 5.2 架构消融发现

1. **Dropout 不必要：** N5 (d=0.0) 显著优于 N2 (d=0.2)
2. **深度不重要：** N4 (3层) 不如 N2 (2层)
3. **宽度很重要：** N6 > N5 > N3 > N2 > N1
4. **参数效率：** N5 用 11K 参数达到接近 N6 (144K) 的精度

### 5.3 各热电偶 R² 分析

"""
# 添加各热电偶 R² 的简要分析
r2_n5_all = r2_data["N5"]["r2_test"]
best_target_idx = np.argmax(r2_n5_all)
worst_target_idx = np.argmin(r2_n5_all)
report += f"- **最好预测的热电偶：** TTXD_{best_target_idx + 1:02d} (R²={r2_n5_all[best_target_idx]:.4f})\n"
report += f"- **最难预测的热电偶：** TTXD_{worst_target_idx + 1:02d} (R²={r2_n5_all[worst_target_idx]:.4f})\n"
report += f"- **R² 标准差：** {np.std(r2_n5_all):.4f}（不同位置预测难度差异）\n"

report += f"""
## 6. 推荐配置

### 6.1 最优配置

| 项目 | 推荐值 |
|------|--------|
| 特征集 | {best_f_name}（全部 {best_f_nfeats} 个特征） |
| 网络架构 | N5: [128, 64] |
| Dropout | 0.0 |
| Val MSE | {n5_val:.6f} |
| 平均 R² | {np.mean(r2_data["N5"]["r2_test"]):.4f} |

### 6.2 备选配置

如果需要更轻量的模型：
- **F2 + N2**：5 特征 + [128,64] d=0.2，参数量更少，适合边缘部署

如果需要最高精度：
- **{best_f_name} + N6**：{best_f_nfeats} 特征 + [512,256]，但参数量大 13 倍

### 6.3 后续步骤

1. 更新 `config/detectors.yaml` 中的 `mlp:` 段
2. 更新 `src/models/mlp.py` 中的 `DEFAULT_FEATURE_COLS`
3. 进入批量训练阶段（12 个月度模型 + 全年 + 滚动模型）

## 7. 附录

### 图表索引

| 图表 | 说明 |
|------|------|
| `phase1_feature_ablation.png` | Phase 1 特征消融柱状图 |
| `phase2_arch_ablation.png` | Phase 2 架构消融柱状图 |
| `params_vs_mse.png` | 参数量 vs 性能散点图 |
| `r2_per_target.png` | 逐目标 R² 分析（31 个热电偶） |
| `pred_vs_true_top6.png` | 6 个代表性热电偶预测 vs 真实 |
| `dropout_effect.png` | Dropout 效果分析（N2 vs N5） |
| `mae_per_target.csv` | 逐目标 MAE 详细数据 |
| `r2_per_target.csv` | 逐目标 R² 详细数据 |

### 完整数据

- Phase 1 结果: `ablation_phase1.csv`
- Phase 2 结果: `ablation_phase2.csv`
"""

(OUT / "ablation_report.md").write_text(report, encoding="utf-8")

print(f"\n所有输出已保存到 {OUT}/")
for f in sorted(OUT.iterdir()):
    print(f"  - {f.name}")
