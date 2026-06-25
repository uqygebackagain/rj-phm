# rj_phm 残差异常检测平台 — 设计文档

日期：2026-06-24
状态：已批准

---

## 一、项目定位

燃气轮机传感器数据 → 残差异常检测 → 运行状态评估。

多模型（PCA / MLP+NARX / LSTM / CNN-AE / Z-score / Spectral Entropy），统一 `BaseDetector` 接口，支持消融实验和横向对比。

## 二、目录结构

```
rj_phm/
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── sources.py              # YAML配置+列名展开
│   │   └── preprocessing.py        # [迁移NJRJ] DataCleaner+DataNormalizer
│   ├── models/
│   │   ├── base.py                 # BaseDetector 抽象基类
│   │   ├── pca/
│   │   │   ├── detector.py         # PCA → T²+Q 残差 [迁移DB]
│   │   │   └── config.py
│   │   ├── mlp/
│   │   │   ├── detector.py         # MLP预测残差 [迁移DB]
│   │   │   ├── narx.py             # NARX变体
│   │   │   └── config.py
│   │   ├── lstm/
│   │   │   ├── detector.py         # LSTM预测残差 [迁移NJRJ]
│   │   │   └── config.py
│   │   ├── cnn_ae/
│   │   │   ├── detector.py         # CNN-AE重构残差 [新写]
│   │   │   └── config.py
│   │   └── zscore/
│   │       └── detector.py         # Z-score横向比较 [迁移DB]
│   ├── preprocessing/
│   │   ├── scalers.py
│   │   └── windowing.py            # 滑动窗口 [迁移NJRJ]
│   └── evaluation/
│       ├── residuals.py            # 残差分析：阈值选择、异常评分
│       └── comparison.py           # 多方法对比
├── experiments/                     # Jupytext notebooks
│   ├── 00_stage_detection/         # S1-S5阶段检测验证
│   ├── 01_pca/
│   ├── 02_mlp/
│   ├── 03_lstm/
│   ├── 04_cnn_ae/
│   ├── 05_comparison/
│   └── 06_others/
├── config/
│   ├── data_sources.yaml            # [已有]
│   └── detectors.yaml               # 各检测器默认超参数
├── tests/
│   ├── test_stage_boundaries.py     # S1-S5阶段检测专用测试
│   ├── test_preprocessing.py
│   └── test_detectors.py
├── models/                          # 训练后权重（gitignored）
├── data/                            # junction到NJRJ（gitignored）
├── pyproject.toml
└── .gitignore
```

## 三、Detector 统一接口

```python
from abc import ABC, abstractmethod
import numpy as np

class BaseDetector(ABC):

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "BaseDetector":
        """训练检测器。y对无监督方法可选。"""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """返回预测/重构值，与X同shape。"""

    def residual(self, X: np.ndarray) -> np.ndarray:
        """默认绝对值残差。子类可覆盖（如PCA需联合T²+Q）。"""
        return np.abs(X - self.predict(X))

    @abstractmethod
    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """返回(n_samples,)异常分数，越大越异常。"""

    def threshold(self, alpha: float = 0.95) -> float:
        """基于训练残差分布的分位数阈值。"""

    def save(self, path: str) -> None: ...
    def load(cls, path: str) -> "BaseDetector": ...
```

## 四、模型路线图（实施顺序）

| 序号 | 模型 | 来源 | 核心方法 | 消融维度 |
|------|------|------|----------|----------|
| 0 | **S1-S5阶段检测** | 迁移DB stage_boundaries.py | 启停循环+五阶段分割 | 阈值参数、间隙处理策略 |
| 1 | **PCA** | 迁移DB pca_monitor.py | T²+SPE+Bootstrap阈值+贡献度分解 | n_components、OLS校正、分工况vs全局 |
| 2 | **MLP+NARX** | 迁移DB ttxd_model.py | 6工况→31热电偶预测残差 | 深度/宽度/BN/Dropout/特征组合/NARX步长 |
| 3 | **LSTM** | 迁移NJRJ | 60步窗口→脉冲幅值预测残差 | 序列长度/层数/hidden_size/双向 |
| 4 | **CNN-AE** | 新写 | 1D-CNN编码→解码重构残差 | kernel/瓶颈维度/深度 |
| 5+ | Z-score / Spectral Entropy / CDM Baseline | 迁移DB | 轻量级方法 | — |

## 五、关键前提：S1-S5 阶段检测

**重要性：** 南京燃机属调峰机组，日启停频繁。不分割运行阶段，所有残差分析都会被启停过渡态污染。

**参考项目状态：**
- DB 已有 `stage_boundaries.py`（359行），含三状态机（停止/盘车/运行）+ S1-S5 阶段检测
- NJRJ 无此模块（这也是NJRJ分析的一个弱点）

**迁移+增强内容：**
- 三状态机：转速 < 500 rpm → 停止；500-2980 → 盘车；≥ 2980 → 运行
- S1-S5 阶段：点火检测（燃料>0.1 + 转速>700）、并网（功率>1MW）、IGV最小值、解列（功率<1MW）
- 间隙处理：>30分钟分割不同运行段
- 输出：每行数据标记 `[stop/cranking/running, S1/S2/S3/S4/S5]`

**测试策略：** 用已知启停时间的人工标注数据做精确率/召回率验证。

## 六、执行模式

你设定目标，我自动执行，产出评估报告：

1. **目标设定**（你）："迁移PCA检测器并跑通2025年基线"
2. **执行**（我）：按规划完成编码、迁移、测试、实验
3. **产出**（每次迭代结束）：
   - 实验 notebook 含结果和可视化
   - `reports/<model>_evaluation.md` 含评估报告：检出率、阈值效果、计算时间估算
   - 对完整训练/推理时间的估算建议

## 七、分步实施路径

### Step 0: S1-S5 阶段检测迁移 ← 第一步
- [ ] 从DB迁移 `stage_boundaries.py` 核心逻辑
- [ ] 适配 rj_phm 数据接口（data_sources → 读取parquet）
- [ ] 专用测试：人工标注启停时间 vs 检测结果
- [ ] experiments/00_stage_detection/ notebook
- [ ] 运行完整年数据，统计启停次数/阶段分布

### Step 1: 项目骨架加固
- [x] data_sources.py + YAML配置
- [x] pyproject.toml (ruff+pyright)
- [x] 数据junction链接验证
- [ ] BaseDetector 基类
- [ ] evaluation/residuals.py 残差分析工具
- [ ] data/preprocessing.py（从NJRJ迁移）
- [ ] preprocessing/scalers.py + windowing.py

### Step 2: PCA检测器 ← 第一个对比模型
- [ ] 迁移DB pca_monitor.py（T²+SPE+Bootstrap）
- [ ] 包装为 PCA Detector
- [ ] 消融实验
- [ ] 对2025~2026数据跑基线 → 评估报告

### Step 3~7：逐个推进后续模型

## 八、参考项目资产汇总

### E:\DB — 主要迁移来源
| 文件 | 行数 | 迁移目标 |
|------|------|----------|
| stage_boundaries.py | 359 | preprocessing/（高优先级） |
| pca_monitor.py | 707 | models/pca/ |
| ttxd_model.py | 419 | models/mlp/ |
| zscore.py | 259 | models/zscore/ |
| spectral_entropy.py | 263 | models/（可选） |
| cdm_baseline.py | 1084 | models/（可选） |
| data_quality.py | 167 | data/（参考） |
| config.py + 5 yaml | 176 | 参考配置模式 |

### E:\NJRJ — LSTM + 预处理
| 文件 | 行数 | 迁移目标 |
|------|------|----------|
| preprocessing.py | 187 | data/preprocessing.py |
| 05_rul_prediction/*.py | 940 | models/lstm/ + preprocessing/windowing.py |
| models/lstm_pulse_5dim.pt | — | models/ |

## 九、未纳入范围（YAGNI）

- 不部署 Dash/Streamlit 应用
- 不维护 Keras/TF 分支
- 不做 EOH/RUL 寿命计算
- 不做实时推理管道
- 不做 CMAPSS 仿真数据