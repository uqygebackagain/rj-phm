# rj-phm — 燃气轮机PHM研究

## 包管理

- 使用 `uv`（不是 pip/conda）：`uv add <pkg>`、`uv run <cmd>`
- 所有命令通过 `uv run` 执行

## 开发命令

```bash
uv run pytest               # 全部测试
uv run pytest tests/xxx.py  # 单个文件
uv run pytest -k "name"     # 按名称筛选
uv run ruff check src/      # 代码检查
uv run pyright              # 类型检查
uv run python scripts/xxx.py
```

顺序：`ruff -> pyright -> pytest`

## 架构

```
src/
  data_sources.py          # 从 YAML 读取 parquet 数据
  preprocessing/            # 工况筛选、阶段检测、分割、缩放、窗口化
  models/                   # BaseDetector（抽象基类）、PCA、MLP、ModelRegistry
  evaluation/               # 指标计算、残差分析、对比
config/
  data_sources.yaml         # 传感器定义（244 列）
  conditions.yaml           # 工况条件（如 high_load、full_load）
  detectors.yaml            # 检测器默认超参数
```

项目引用：`E:/NJRJ` 提供 parquet 原始数据（通过 junction 挂载到 `data/`），`E:/DB` 提供 DCS 分析参考。

## 关键约定

- **ruff**: line-length=100, double quotes, target py313
- **pyright**: standard mode
- **Python >= 3.13 必需**
- 工况循环 ID 格式：`C01`, `C02`, ...
- 中文 matplotlib：`plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]; plt.rcParams["axes.unicode_minus"] = False`
- 模型通过 `ModelRegistry` 管理，存储于 `models/registry/<type>/<model_id>/`

## 数据

- Parquet 格式，按 `YYYY/MM/sensors.parquet` 组织
- 采样率 0.5 Hz（2 秒），宽表布局，244 列
- 加载入口：`src.data_sources.read_dataframe(year, month, columns=...)`
- 一站式工况筛选：`src.preprocessing.conditions.load_periods(periods, condition_name)`

## 测试注意

- `conftest.py` 提供 session 级 `df_2025_04` fixture（约 130 万行真实 parquet 数据）
- 部分测试使用合成数据（`test_pca`、`test_mlp`），部分依赖真实数据（`test_conditions::TestLoadPeriods`、`test_stage_boundaries`）
- `test_data_access.png` 在 `.gitignore` 中

## 当前状态

- 实验：00-stage_detection（完成）、01-pca、02-mlp（有代码）；03-lstm~06-others（占位）
- 典型工作流：`load_periods()` → 工况筛选 → `detect_cycles()` → 训练检测器 → 评估残差
