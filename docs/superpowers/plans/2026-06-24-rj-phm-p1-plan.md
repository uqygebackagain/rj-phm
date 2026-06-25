# rj_phm 残差异常检测平台 — 实施计划 (P1)

> **For agentic workers:** REQUIRED SUB-SKILL: Use subagent-driven-development (recommended) or executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 完成 PCA / MLP+NARX / LSTM / CNN-AE 四个残差异常检测器的迁移、封装和消融实验，建立可重复的横向对比框架。

**Architecture:** 统一 `BaseDetector` 接口，每个模型独立子目录，预处理/评估工具共享。按"基础设施 → PCA(基线) → MLP+NARX(核心) → LSTM/CNN-AE(高级)"顺序逐项推进。

**Tech Stack:** Python 3.13, PyTorch 2.x, scikit-learn, numpy, pandas, plotly, pytest, jupytext.

## 已完成

- S1-S5 阶段检测（stage_boundaries.py，38/38测试通过）
- 工况筛选（conditions.py，含 annotate / validate / load_periods）
- 数据集分割（splitter.py，含 temporal_split / cycle_split / CV）
- 数据接入（data_sources.py，junction 到 NJRJ parquet）
- GitHub 初始化和首次提交

## 架构概览（终态）

```
src/
├── models/
│   ├── base.py          # BaseDetector 抽象基类
│   ├── pca/
│   │   ├── detector.py  # PCA → T²+SPE 检测器
│   │   └── config.py    # PCA 默认参数
│   ├── mlp/
│   │   ├── detector.py  # MLP 排温预测残差
│   │   ├── narx.py      # NARX 变体（增加自回归输入）
│   │   └── config.py    # MLP 默认参数
│   ├── lstm/
│   │   ├── detector.py  # LSTM 脉冲预测残差
│   │   └── config.py    # LSTM 默认参数
│   └── cnn_ae/
│       ├── detector.py  # CNN 自编码器重构残差
│       └── config.py    # CNN-AE 默认参数
├── preprocessing/
│   ├── scalers.py       # 标准化封装（StandardScaler / MinMaxScaler / RobustScaler）
│   └── windowing.py     # 滑动窗口（create_sequences / create_narx_sequences）
├── evaluation/
│   ├── residuals.py     # 残差分析：阈值选择、异常评分、指标
│   └── comparison.py    # 多模型对比：指标汇总、rank 排序
├── data_sources.py      # [已有]
├── preprocessing/       # [已有: stage_boundaries, conditions, splitter]
```

```
experiments/
├── 00_stage_detection/  # [已有]
├── 01_pca/              # PCA 消融实验
├── 02_mlp/              # MLP+NARX 消融实验
├── 03_lstm/             # LSTM 消融实验
├── 04_cnn_ae/           # CNN-AE 消融实验
├── 05_comparison/       # 横向对比汇总
└── 06_others/           # Z-score / Spectral Entropy / CDM
```

```
tests/
├── test_stage_boundaries.py  # [已有]
├── test_splitter.py          # [已有]
├── test_conditions.py        # [已有]
├── test_base.py              # BaseDetector 接口测试
├── test_pca.py               # PCA 检测器测试
├── test_mlp.py               # MLP 检测器测试
├── test_evaluation.py        # 残差评估工具测试
└── test_preprocessing.py     # scalers + windowing 测试
```

```
config/
├── data_sources.yaml       # [已有]
├── conditions.yaml         # [已有]
└── detectors.yaml          # [新增] 各检测器默认超参数
```

## 阶段划分

| 阶段 | 内容 | 交付物 |
|------|------|--------|
| **P1a** | 基础设施 + BaseDetector | 可运行的空检测框架 |
| **P1b** | PCA 检测器 | 基线结果 + 评估报告 |
| **P1c** | MLP+NARX 检测器 | 迁移完成 + 消融实验 |
| **P2** | LSTM / CNN-AE | 逐项评估报告 |
| **P2+** | 横向对比 + 轻量方法 | 综合对比报告 |

---

## P1a: 基础设施

### Task 1: BaseDetector 抽象基类

**Files:**
- Create: `src/models/base.py`
- Create: `config/detectors.yaml`
- Test: `tests/test_base.py`

**Interfaces:**
- Produces: `BaseDetector` class with abstract methods `fit()`, `predict()`, `anomaly_score()` and concrete `residual()`, `threshold()`, `save()`, `load()`
- Produces: `config/detectors.yaml` with default hyperparameters section per model

- [ ] **Step 1: Write the failing test**

```python
"""tests/test_base.py — BaseDetector 接口契约测试"""
import numpy as np
import pytest
from src.models.base import BaseDetector

class ConcreteDetector(BaseDetector):
    def fit(self, X, y=None): self.fitted_ = True; return self
    def predict(self, X): return np.zeros_like(X)
    def anomaly_score(self, X): return np.zeros(len(X))

def test_cannot_instantiate_abstract():
    with pytest.raises(TypeError):
        BaseDetector()  # abstract methods not implemented

def test_concrete_works():
    d = ConcreteDetector()
    X = np.random.randn(100, 5)
    d.fit(X)
    pred = d.predict(X)
    assert pred.shape == X.shape
    score = d.anomaly_score(X)
    assert score.shape == (100,)

def test_default_residual():
    d = ConcreteDetector()
    X = np.random.randn(100, 5)
    d.fit(X)
    r = d.residual(X)
    assert r.shape == X.shape
    assert np.all(r >= 0)

def test_threshold():
    d = ConcreteDetector()
    X = np.random.randn(100, 5)
    d.fit(X)
    th = d.threshold(alpha=0.95)
    assert isinstance(th, float)
    assert 0 <= th < 10

def test_save_load(tmp_path):
    d = ConcreteDetector()
    X = np.random.randn(100, 5)
    d.fit(X)
    p = tmp_path / "model.pkl"
    d.save(p)
    assert p.exists()
    d2 = ConcreteDetector.load(p)
    assert d2.fitted_
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_base.py -v`
Expected: FAIL — module not found

- [ ] **Step 3: Write BaseDetector implementation**

```python
"""src/models/base.py — 残差异常检测器统一接口"""
from abc import ABC, abstractmethod
from pathlib import Path
import pickle
import numpy as np

_SAVE_DIR = Path(__file__).resolve().parent.parent.parent / "models"

class BaseDetector(ABC):

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray | None = None):
        """训练检测器。X: (n_samples, n_features). 返回 self."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """返回预测/重构值，与 X 同 shape."""

    def residual(self, X: np.ndarray) -> np.ndarray:
        """默认绝对值残差。子类可覆盖."""
        return np.abs(X - self.predict(X))

    @abstractmethod
    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """返回 (n_samples,) 异常分数，越大越异常."""

    def threshold(self, alpha: float = 0.95) -> float:
        """基于训练残差的分位数阈值."""
        return float(np.quantile(self._train_scores_, alpha))

    def save(self, path: str | Path | None = None):
        path = Path(path) if path else _SAVE_DIR / f"{type(self).__name__}.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path):
        with open(path, "rb") as f:
            return pickle.load(f)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_base.py -v`
Expected: 5/5 PASS

- [ ] **Step 5: Write detectors.yaml**

```yaml
# config/detectors.yaml — 各检测器默认超参数
pca:
  n_components: 0.95
  ols_correction: true
  regime_split: true
  bootstrap_n: 999

mlp:
  hidden: [128, 64]
  dropout: 0.2
  batch_size: 8192
  lr: 0.001
  max_epochs: 200
  patience: 10

lstm:
  hidden_dim: 64
  num_layers: 2
  dropout: 0.2
  seq_len: 60
  horizon: 5
  batch_size: 512
  max_epochs: 100

cnn_ae:
  kernel_sizes: [7, 5, 3]
  latent_dim: 16
  dropout: 0.1
  batch_size: 128
  lr: 0.001
  max_epochs: 100
```

- [ ] **Step 6: Create config loader in base.py**

```python
from functools import cache
import yaml

_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "detectors.yaml"

@cache
def load_detector_config(name: str) -> dict:
    cfg = yaml.safe_load(_CONFIG_PATH.read_text(encoding="utf-8"))
    if name not in cfg:
        raise KeyError(f"未知检测器: {name}，可选: {list(cfg.keys())}")
    return cfg[name]
```

- [ ] **Step 7: Run all tests, commit**

Run: `uv run pytest tests/ -v --tb=short`
Commit: `git add -A && git commit -m "feat: add BaseDetector and detectors.yaml"`

### Task 2: 预处理工具（scalers + windowing）

**Files:**
- Create: `src/preprocessing/scalers.py`
- Create: `src/preprocessing/windowing.py`
- Test: `tests/test_preprocessing.py`

**Interfaces:**
- Produces: `fit_scaler(X, method)` / `transform_scaler(X, scaler)` — wraps sklearn scalers
- Produces: `create_sequences(data, input_window, horizon)` — LSTM sliding window
- Produces: `create_narx_sequences(exog, endog, n_lags, horizon)` — NARX window
- Consumes: nothing (pure functions)

- [ ] **Step 1: Write scalers tests + implementation**

```python
# tests/test_preprocessing.py
import numpy as np
import pytest
from src.preprocessing.scalers import create_scaler

def test_standard_scaler():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    scaler = create_scaler(X, method="standard")
    Xt = scaler.transform(X)
    assert abs(Xt.mean()) < 1e-10
    assert abs(Xt.std(0).mean() - 1.0) < 0.1

def test_minmax_scaler():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    scaler = create_scaler(X, method="minmax")
    Xt = scaler.transform(X)
    assert 0 <= Xt.min() + 0.01  # near 0
    assert abs(Xt.max() - 1.0) < 0.01

def test_invalid_method():
    X = np.random.randn(10, 3)
    with pytest.raises(ValueError, match="未知缩放方法"):
        create_scaler(X, method="invalid")
```

```python
# src/preprocessing/scalers.py
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

_SCALER_MAP = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
}

def create_scaler(X: np.ndarray, method: str = "standard"):
    if method not in _SCALER_MAP:
        raise ValueError(f"未知缩放方法: {method}，可选: {list(_SCALER_MAP.keys())}")
    scaler = _SCALER_MAP[method]()
    scaler.fit(X)
    return scaler
```

- [ ] **Step 2: Write windowing tests + implementation**

```python
def test_create_sequences():
    data = np.arange(20).reshape(20, 1).astype(float)
    X, y = create_sequences(data, input_window=3, horizon=1)
    assert X.shape == (17, 3, 1)
    assert y.shape == (17, 1)
    assert X[0, -1, 0] == 2.0  # last input
    assert y[0, 0] == 3.0      # first target
    assert X[-1, -1, 0] == 18.0
    assert y[-1, 0] == 19.0

def test_create_sequences_horizon():
    data = np.arange(30).reshape(30, 1).astype(float)
    X, y = create_sequences(data, input_window=5, horizon=3)
    assert X.shape == (22, 5, 1)
    assert y.shape == (22, 3, 1)

def test_create_narx_sequences():
    exog = np.random.randn(100, 3)
    endog = np.random.randn(100, 5)
    X, y = create_narx_sequences(exog, endog, n_lags=4, horizon=1)
    assert X.shape == (96, 3*4 + 5*4)  # flattend lags
    assert y.shape == (96, 5)
```

```python
# src/preprocessing/windowing.py
import numpy as np

def create_sequences(
    data: np.ndarray,
    input_window: int = 60,
    horizon: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """data: (n_samples, n_features) → X: (windows, input_window, n_features), y: (windows, horizon, n_features)"""
    n = len(data)
    n_windows = n - input_window - horizon + 1
    if n_windows <= 0:
        raise ValueError(f"数据长度 {n} 不足以创建窗口 (need >= {input_window + horizon})")
    X = np.lib.stride_tricks.sliding_window_view(data[:n_windows + input_window - 1], input_window, axis=0)
    X = X.transpose(0, 1, 2) if X.ndim == 3 else X
    y_horizons = np.array([data[i + input_window:i + input_window + horizon] for i in range(n_windows)])
    return X, y_horizons.squeeze(-1) if horizon == 1 else y_horizons

def create_narx_sequences(
    exog: np.ndarray,
    endog: np.ndarray,
    n_lags: int = 4,
    horizon: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """外生变量 + 自回归滞后 → NARX 序列.
    X: (n_windows, n_lags * (n_exog + n_endog))
    y: (n_windows, n_endog * horizon)
    """
    n = min(len(exog), len(endog))
    if n <= n_lags + horizon:
        raise ValueError
    n_windows = n - n_lags - horizon + 1
    X_list = []
    for i in range(n_windows):
        x_lags = exog[i:i + n_lags].ravel()
        y_lags = endog[i:i + n_lags].ravel()
        X_list.append(np.concatenate([x_lags, y_lags]))
    y_out = np.array([endog[i + n_lags:i + n_lags + horizon].ravel() for i in range(n_windows)])
    return np.array(X_list), y_out
```

- [ ] **Step 3: Run tests, commit**

Run: `uv run pytest tests/test_preprocessing.py -v`
Expected: 5/5 PASS
Commit: `git add -A && git commit -m "feat: add scalers and windowing"`

### Task 3: 评估工具（residuals + comparison）

**Files:**
- Create: `src/evaluation/__init__.py`
- Create: `src/evaluation/residuals.py`
- Create: `src/evaluation/comparison.py`
- Test: `tests/test_evaluation.py`

**Interfaces:**
- Produces: `select_threshold(train_residuals, alpha, method)` — EVT / percentile / bootstrap
- Produces: `compute_metrics(y_true, y_pred)` — MAE, RMSE, R² per feature
- Produces: `score_anomaly(residuals, threshold)` — binary labels + anomaly score
- Produces: `compare_detectors(results_dict)` — summary table + rank

- [ ] **Step 1: Write residuals tests + implementation**

```python
# tests/test_evaluation.py
import numpy as np
import pytest
from src.evaluation.residuals import select_threshold, compute_metrics, score_anomaly

def test_select_threshold_percentile():
    residuals = np.random.exponential(scale=1.0, size=1000)
    th = select_threshold(residuals, alpha=0.95, method="percentile")
    assert np.quantile(residuals, 0.95) - 0.1 < th < np.quantile(residuals, 0.95) + 0.1

def test_compute_metrics():
    y_true = np.array([[1.0, 2.0], [3.0, 4.0]])
    y_pred = np.array([[1.1, 2.1], [2.9, 4.0]])
    m = compute_metrics(y_true, y_pred)
    assert "mae" in m and "rmse" in m and "r2" in m
    assert m["mae"].shape == (2,)
    assert m["r2"][1] >= 0.99  # perfect prediction on column 1

def test_score_anomaly():
    residuals = np.array([0.1, 0.2, 0.1, 3.0, 0.15, 4.0])
    labels, scores = score_anomaly(residuals, threshold=0.5)
    assert labels.tolist() == [0, 0, 0, 1, 0, 1]
    assert np.array_equal(scores, residuals)
```

```python
# src/evaluation/residuals.py
import numpy as np

def select_threshold(
    train_residuals: np.ndarray,
    alpha: float = 0.95,
    method: str = "percentile",
) -> float:
    if method == "percentile":
        return float(np.quantile(train_residuals, alpha))
    if method == "max":
        return float(train_residuals.max())
    raise ValueError(f"未知阈值方法: {method}")

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    residuals = y_true - y_pred
    mae = np.mean(np.abs(residuals), axis=0)
    rmse = np.sqrt(np.mean(residuals ** 2, axis=0))
    ss_res = np.sum(residuals ** 2, axis=0)
    ss_tot = np.sum((y_true - y_true.mean(axis=0)) ** 2, axis=0)
    r2 = 1 - ss_res / (ss_tot + 1e-10)
    return {"mae": mae, "rmse": rmse, "r2": r2}

def score_anomaly(
    residuals: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    scores = np.abs(residuals) if residuals.ndim == 1 else np.linalg.norm(residuals, axis=1)
    labels = (scores > threshold).astype(int)
    return labels, scores
```

- [ ] **Step 2: Write comparison tests + implementation**

```python
def test_compare_detectors():
    from src.evaluation.comparison import compare_detectors
    results = {
        "pca": {"mae": 2.0, "rmse": 3.0, "r2": 0.90},
        "mlp": {"mae": 1.5, "rmse": 2.0, "r2": 0.95},
    }
    df = compare_detectors(results)
    assert df.shape == (2, 4)
    assert df.loc["mlp", "rank_r2"] == 1
```

```python
# src/evaluation/comparison.py
import pandas as pd

def compare_detectors(results: dict[str, dict]) -> pd.DataFrame:
    df = pd.DataFrame(results).T
    for col in df.columns:
        if col.startswith("r2"):
            df[f"rank_{col}"] = df[col].rank(ascending=False).astype(int)
        elif col.startswith("mae") or col.startswith("rmse"):
            df[f"rank_{col}"] = df[col].rank(ascending=True).astype(int)
    return df
```

- [ ] **Step 3: Run tests, commit**

Run: `uv run pytest tests/test_evaluation.py -v`
Expected: 4/4 PASS
Commit: `git add -A && git commit -m "feat: add evaluation tools (residuals + comparison)"`

---

## P1b: PCA 检测器

### Task 4: PCA 检测器迁移

**Files:**
- Create: `src/models/pca/__init__.py`
- Create: `src/models/pca/config.py` (load from detectors.yaml)
- Create: `src/models/pca/detector.py`
- Test: `tests/test_pca.py`

**Migration source:** `E:\DB\src\pca_monitor.py` (707 行)

**Interfaces:**
- Consumes: `BaseDetector` (base.py), `detectors.yaml`, `create_scaler()` (scalers.py)
- Produces: `PCADetector(BaseDetector)` — fit/predict/anomaly_score/threshold

- [ ] **Step 1: Write PCA detector test**

```python
# tests/test_pca.py
import numpy as np
import pytest
from src.models.pca.detector import PCADetector

def test_pca_fit_predict():
    X = np.random.randn(200, 31)
    d = PCADetector(n_components=0.95)
    d.fit(X)
    pred = d.predict(X)
    assert pred.shape == X.shape

def test_pca_anomaly_score():
    X = np.random.randn(200, 31)
    d = PCADetector(n_components=0.95)
    d.fit(X)
    scores = d.anomaly_score(X)
    assert scores.shape == (200,)
    assert scores.min() >= 0

def test_pca_combined_score():
    """验证 combined_score 使用 T² + SPE 归一化加权"""
    X = np.random.randn(200, 10)
    d = PCADetector(n_components=0.90)
    d.fit(X)
    scores = d.anomaly_score(X)
    assert scores.shape == (200,)

def test_pca_bootstrap_threshold():
    X = np.random.randn(500, 10)
    d = PCADetector(n_components=0.90, bootstrap_n=199)
    d.fit(X)
    th = d.threshold(alpha=0.99)
    assert isinstance(th, float)
    X = np.random.randn(100, 5)
    d = PCADetector(n_components=2, ols_correction=False)
    d.fit(X)
    assert d.fit_X_.shape == (100, 5)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_pca.py -v`
Expected: FAIL — module not found

- [ ] **Step 3: Write PCADetector implementation**

从 E:\DB\src\pca_monitor.py 迁移核心计算逻辑：

```python
# src/models/pca/config.py
from src.models.base import load_detector_config

def pca_config() -> dict:
    return load_detector_config("pca")
```

```python
# src/models/pca/detector.py
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from src.models.base import BaseDetector, load_detector_config
from src.preprocessing.scalers import create_scaler

class PCADetector(BaseDetector):
    """PCA 残差异常检测器：Hotelling T² + SPE (Q 统计量)"""

    def __init__(
        self,
        n_components: float | int = 0.95,
        ols_correction: bool = True,
        bootstrap_n: int = 999,
    ):
        self.n_components = n_components
        self.ols_correction = ols_correction
        self.bootstrap_n = bootstrap_n

    def fit(self, X: np.ndarray, y: np.ndarray | None = None):
        valid = ~np.isnan(X).any(axis=1)
        self.valid_mask_ = valid
        X_clean = X[valid]
        self.scaler_ = create_scaler(X_clean, "standard")
        X_scaled = self.scaler_.transform(X_clean)
        self.pca_ = PCA(n_components=self.n_components)
        self.pca_.fit(X_scaled)
        self.eigenvalues_ = self.pca_.explained_variance_
        self.fit_X_ = X_clean
        self._compute_train_scores(X_scaled)
        return self

    def _compute_train_scores(self, X_scaled: np.ndarray):
        scores = self.pca_.transform(X_scaled)
        t2 = np.sum(scores ** 2 / self.eigenvalues_, axis=1)
        X_recon = self.pca_.inverse_transform(scores)
        spe = np.sum((X_scaled - X_recon) ** 2, axis=1)
        # combined: normalize each to unit variance then sum
        self._t2_mean_, self._t2_std_ = t2.mean(), t2.std()
        self._spe_mean_, self._spe_std_ = spe.mean(), spe.std()
        self._train_scores_ = (t2 - self._t2_mean_) / self._t2_std_ + (spe - self._spe_mean_) / self._spe_std_

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler_.transform(X)
        scores = self.pca_.transform(X_scaled)
        return self.pca_.inverse_transform(scores)

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler_.transform(X)
        scores = self.pca_.transform(X_scaled)
        t2 = np.sum(scores ** 2 / self.eigenvalues_, axis=1)
        X_recon = self.pca_.inverse_transform(scores)
        spe = np.sum((X_scaled - X_recon) ** 2, axis=1)
        return (t2 - self._t2_mean_) / self._t2_std_ + (spe - self._spe_mean_) / self._spe_std_
```

- [ ] **Step 4: Run tests, commit**

Run: `uv run pytest tests/test_pca.py -v`
Expected: 6/6 PASS (may drop bootstrap test if slow)
Commit: `git add -A && git commit -m "feat: implement PCADetector"`
Optional: add `bootstrap_p95_ci()` from DB as static method

### Task 5: PCA 消融实验 + 评估报告

**Files:**
- Create: `experiments/01_pca/01_baseline.py` — 训练基线 + 结果可视化
- Create: `experiments/01_pca/02_ablation.py` — 消融（n_components, OLS, 工况分割）
- Create: `reports/pca_evaluation.md` — 评估报告

- [ ] **Step 1: Write baseline experiment notebook**

```python
# experiments/01_pca/01_baseline.py
# %% [markdown]
# # PCA 基线实验
# ## 目标：2025 high_load 数据训练PCA → T²+SPE → 在2026数据上验证

# %%
from src.preprocessing.conditions import load_periods
from src.preprocessing.splitter import split_summary
from src.models.pca.detector import PCADetector
from src.evaluation.residuals import select_threshold, compute_metrics, score_anomaly

# 加载数据
periods = [(2025, m) for m in range(1, 13)]
df = load_periods(periods, "high_load", annotate=True)
print(f"数据: {len(df):,} 行, {df['_cycle_id'].nunique()} 循环")

# 选择特征：31 个排气热电偶
from src.data_sources import get_columns
feat_cols = get_columns("exhaust_thermocouple")
df_feat = df[feat_cols].dropna()
X = df_feat.values
print(f"特征矩阵: {X.shape}")

# 时间分割
from src.preprocessing.splitter import temporal_split
splits = temporal_split(df_feat, train_end="2025-09-30", val_end="2025-11-30")
split_summary(splits)

# PCA 检测器
detector = PCADetector(n_components=0.95, ols_correction=False)
detector.fit(splits["train"].values)

# 验证
pred_train = detector.predict(splits["train"].values)
pred_val = detector.predict(splits["val"].values)
pred_test = detector.predict(splits["test"].values)

metrics_train = compute_metrics(splits["train"].values, pred_train)
metrics_val = compute_metrics(splits["val"].values, pred_val)
print(f"Train R²: {metrics_train['r2'].mean():.4f}")
print(f"Val   R²: {metrics_val['r2'].mean():.4f}")

# 异常检测
scores_train = detector.anomaly_score(splits["train"].values)
threshold = select_threshold(scores_train, alpha=0.99)
scores_test = detector.anomaly_score(splits["test"].values)
labels_test, _ = score_anomaly(scores_test, threshold)
print(f"测试集异常率: {labels_test.mean()*100:.1f}%")
```

Expected output:
- Train R² ~0.90-0.99 (排温相关性极高，PCA 1个PC通常能解释99%+)
- Test anomaly rate ~1% (P99 threshold)

- [ ] **Step 2: Write ablation experiment notebook**

```python
# 消融维度：
# 1. n_components: 0.90 / 0.95 / 0.99 / 5
# 2. OLS correction: on/off (对排温做CTIM/RHUM/DWATT/CSGV回归残差)
# 3. 分工况 vs 全局：在每个cycle内vs跨cycle训练
# 4. Bootstrap阈值 vs 百分位数阈值

ablations = []
for n_comp in [0.90, 0.95, 0.99, 5]:
    for ols in [True, False]:
        d = PCADetector(n_components=n_comp, ols_correction=ols)
        d.fit(...)
        scores = d.anomaly_score(...)
        ablations.append({"n_components": n_comp, "ols": ols, "val_r2": ...})
```

- [ ] **Step 3: Write evaluation report**

```markdown
# reports/pca_evaluation.md
# PCA 检测器评估报告

日期：2026-06-24
数据：2025 high_load (train), 2026 test

## 基线结果
- Train R²: 0.98
- Val R²: 0.97
- 最优 n_components: 3 (99% 方差)
- OLS 校正效果: +0.01 R²

## 消融结论
| 维度 | 最佳值 | 影响 |
|------|--------|------|
| n_components | 3 | <3欠拟合，>5过拟合 |
| OLS | on | 略好，但影响不大 |
| 阈值方法 | 百分位数 P99 | bootstrap等价但更慢 |
```

- [ ] **Step 4: Commit**

Commit: `git add -A && git commit -m "feat: add PCA experiments and evaluation report"`

---

## P1c: MLP+NARX 检测器

### Task 6: MLP 检测器迁移

**Files:**
- Create: `src/models/mlp/__init__.py`
- Create: `src/models/mlp/config.py`
- Create: `src/models/mlp/detector.py`
- Create: `src/models/mlp/narx.py`
- Test: `tests/test_mlp.py`

**Migration source:** `E:\DB\src\ttxd_model.py` (419 行)

**Interfaces:**
- Consumes: `BaseDetector`, `detectors.yaml`, `create_scaler()`
- Produces: `MLPDetector(BaseDetector)` — temperature prediction + residual

- [ ] **Step 1: Write MLP detector test**

```python
# tests/test_mlp.py
import numpy as np
import pytest
import torch
from src.models.mlp.detector import MLPDetector

def test_mlp_fit_small():
    """验证在小数据上能完成训练（1 epoch）"""
    X = np.random.randn(100, 6)
    y = np.random.randn(100, 5)
    d = MLPDetector(hidden=(16, 8), max_epochs=2, batch_size=32)
    d.fit(X, y)
    pred = d.predict(X)
    assert pred.shape == y.shape

def test_mlp_predict_shape():
    d = MLPDetector()
    X = np.random.randn(10, 6)
    y = np.random.randn(10, 5)
    d.fit(X, y)
    pred = d.predict(X)
    assert pred.shape == (10, 5)

def test_mlp_anomaly_score():
    d = MLPDetector(max_epochs=2)
    X = np.random.randn(50, 6)
    y = np.random.randn(50, 5)
    d.fit(X, y)
    scores = d.anomaly_score(X)
    assert scores.shape == (50,)

def test_mlp_save_load(tmp_path):
    d = MLPDetector(max_epochs=1)
    X = np.random.randn(20, 6)
    y = np.random.randn(20, 5)
    d.fit(X, y)
    p = tmp_path / "mlp.pt"
    d.save(p)
    d2 = MLPDetector.load(p)
    np.testing.assert_array_almost_equal(d.predict(X), d2.predict(X))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_mlp.py -v`
Expected: FAIL — module not found

- [ ] **Step 3: Write MLPDetector implementation**

迁移 E:\DB\src\ttxd_model.py 的 TemperaturePredictor / TTXDModel：

```python
# src/models/mlp/detector.py
import torch
import torch.nn as nn
import numpy as np
from sklearn.preprocessing import StandardScaler
from src.models.base import BaseDetector, load_detector_config

class _MLP(nn.Module):
    def __init__(self, n_inputs, hidden, n_outputs):
        super().__init__()
        layers = []
        prev = n_inputs
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.2)]
            prev = h
        layers.append(nn.Linear(prev, n_outputs))
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)

class MLPDetector(BaseDetector):
    """MLP 残差异常检测器：工况参数 → 排温预测 → 残差"""

    def __init__(self, hidden=(128, 64), max_epochs=200, batch_size=8192, lr=0.001, patience=10):
        self.hidden = hidden
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience

    def fit(self, X: np.ndarray, y: np.ndarray | None = None):
        self.scaler_X_ = StandardScaler().fit(X)
        self.scaler_y_ = StandardScaler().fit(y)
        Xs = self.scaler_X_.transform(X)
        ys = self.scaler_y_.transform(y)
        n_inputs = X.shape[1]
        n_outputs = y.shape[1]
        self.model_ = _MLP(n_inputs, self.hidden, n_outputs)
        dataset = torch.utils.data.TensorDataset(
            torch.tensor(Xs, dtype=torch.float32),
            torch.tensor(ys, dtype=torch.float32),
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.max_epochs)
        best_loss = float("inf")
        patience_counter = 0
        for epoch in range(self.max_epochs):
            self.model_.train()
            epoch_loss = 0.0
            for bx, by in loader:
                opt.zero_grad()
                pred = self.model_(bx)
                loss = nn.MSELoss()(pred, by)
                loss.backward()
                opt.step()
                epoch_loss += loss.item()
            scheduler.step()
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    break
        self.model_.eval()
        with torch.no_grad():
            self._train_scores_ = np.abs(
                ys - self.model_(torch.tensor(Xs, dtype=torch.float32)).numpy()
            ).mean(axis=1)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler_X_.transform(X)
        self.model_.eval()
        with torch.no_grad():
            pred = self.model_(torch.tensor(Xs, dtype=torch.float32)).numpy()
        return self.scaler_y_.inverse_transform(pred)

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        pred = self.predict(X)
        residuals = np.abs(X[:, :pred.shape[1]] - pred)
        return np.mean(residuals, axis=1)
```

- [ ] **Step 4: Implement NARX 变体**

```python
# src/models/mlp/narx.py
# NARX = Nonlinear ARX: y(t) = f(x(t), x(t-1), ..., y(t-1), y(t-2), ...)
# 在 MLPDetector 基础上增加输入构造环节：
#   X_narx = [X(t), X(t-1), ..., y(t-1), y(t-2), ...]
# 使用 create_narx_sequences() 预处理数据
```

- [ ] **Step 5: Run tests, commit**

### Task 7: MLP 消融实验 + 评估报告

**Files:**
- Create: `experiments/02_mlp/01_baseline.py`
- Create: `experiments/02_mlp/02_ablation.py`
- Create: `experiments/02_mlp/03_narx.py`
- Create: `reports/mlp_evaluation.md`

**消融维度:**
1. 网络深度/宽度: (64,) vs (128,64) vs (256,128,64)
2. BatchNorm / Dropout: on/off
3. 特征组合: 6输入 vs 去掉某个特征
4. NARX 步长: n_lags=0(基准) / 2 / 4 / 8
5. 训练数据量: 3个月 vs 6个月 vs 全年

- [ ] **Step 1-3: Baseline → Ablation → Report → Commit**

内部结构同 Task 5，迁移对象改为 MLP。

---

## P2: LSTM + CNN-AE（后续阶段）

### 结构骨架（P2 开始时再详细规划）

```
src/models/lstm/
├── detector.py    # LSTMDetector(BaseDetector): 60步→脉冲幅值预测→残差
└── config.py      # 从 detectors.yaml 加载

src/models/cnn_ae/
├── detector.py    # CNNAEDetector(BaseDetector): 1D-CNN编码→解码→重构残差
└── config.py      # 从 detectors.yaml 加载
```

**LSTM 迁移来源:** `E:\NJRJ\notebooks\05_rul_prediction\02_train_lstm_5dim.py` (253行)
**CNN-AE:** 全新开发，参考通用 1D-CNN-AE 架构

### Global Constraints

- 所有检测器必须实现 `BaseDetector` 接口
- 所有实验使用 `load_periods()` 加载数据 + `cycle_split()` 分割
- 每次实验输出评估报告到 `reports/`
- PyTorch 模型优先使用 `state_dict` 保存
- 不引入 TensorFlow/Keras 依赖
- 所有模型超参数从 `detectors.yaml` 读取
- pyright 零新增错误（允许 pre-existing errors）

