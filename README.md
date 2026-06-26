# rj-phm — 燃气轮机 PHM 数据分析和健康管理研究

基于 GE 9FA 燃气轮机（金陵燃机#2）运行数据的预测性健康管理研究框架。

## 目标

- 从传感器时序数据中自动检测启停工况循环（S1~S5 阶段划分）
- 通过多种异常检测方法（PCA、MLP、LSTM、CNN-AE）监测设备状态退化
- 支持跨月、跨工况的对比评估

## 数据

| 属性 | 说明 |
|------|------|
| 来源 | NJRJ 项目处理的 DCS 原始数据，通过 junction 挂载到 `data/` |
| 格式 | Parquet 宽表，按 `YYYY/MM/sensors.parquet` 组织 |
| 规模 | 244 个传感器测点，0.5 Hz（2 秒间隔），单月约 130 万行 |
| 分类 | 燃烧脉动(180)、排气热电偶(31)、核心参数(16)、排气温度指标(10)、温度分散度(5)、排放(2) |

## 快速开始

```bash
# 安装依赖
uv sync

# 运行全部测试
uv run pytest

# 代码检查 + 类型检查
uv run ruff check src/
uv run pyright

# 数据访问验证
uv run python scripts/test_data_access.py
```

## 项目结构

```
src/
  data_sources.py          # parquet 数据加载（YAML 驱动）
  preprocessing/           # 工况筛选、阶段检测、时序分割、缩放、窗口化
  models/                  # 异常检测器（BaseDetector → PCA、MLP）
  evaluation/              # 残差分析、指标计算、对比
config/
  data_sources.yaml        # 传感器定义
  conditions.yaml          # 工况条件（high_load, full_load, startup 等）
  detectors.yaml           # 检测器默认超参数
experiments/               # 编号实验
  ├── 00_stage_detection/  # 阶段检测（完成）
  ├── 01_pca/              # PCA 异常检测
  ├── 02_mlp/              # MLP 温度预测
  ├── 03_lstm/             # （占位）
  ├── 04_cnn_ae/           # （占位）
  ├── 05_comparison/       # （占位）
  └── 06_others/           # （占位）
tests/                     # pytest 测试
```

## 检测器

| 检测器 | 原理 | 状态 |
|--------|------|------|
| PCADetector | PCA 重构误差 + T²/SPE 统计量，支持 OLS 校正 | 完成 |
| MLPDetector | 工况参数 → 排气温度预测，残差异常评分 | 完成 |
| 其他 | LSTM、CNN-AE（待实现） | 占位 |

## 典型工作流

```python
from src.preprocessing.conditions import load_periods
from src.preprocessing.stage_boundaries import detect_cycles
from src.models.pca import PCADetector

# 1. 加载多月份高负荷工况数据
df = load_periods([(2025, 4), (2025, 5)], "high_load")

# 2. 检测启停循环
cycles = detect_cycles(df)

# 3. 训练检测器
detector = PCADetector().fit(X)

# 4. 评估残差
scores = detector.anomaly_score(X_test)
```

## 环境要求

- Python >= 3.13
- **uv** 包管理器（非 pip/conda）
- 数据 junction：`E:/NJRJ` → `data/`
