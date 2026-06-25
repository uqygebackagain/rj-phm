from abc import ABC, abstractmethod
from functools import cache
from pathlib import Path

import joblib
import numpy as np
import yaml

_SAVE_DIR = Path(__file__).resolve().parent.parent.parent / "models"
_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "detectors.yaml"


class BaseDetector(ABC):
    def __init__(self):
        self._train_scores_: np.ndarray | None = None

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "BaseDetector":
        """训练检测器。X: (n_samples, n_features). 返回 self."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """返回预测/重构值，与 X 同 shape."""

    def residual(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        """默认绝对值残差。y 不为 None 时计算预测误差 (y - predict(X))。"""
        if y is not None:
            return np.abs(y - self.predict(X))
        return np.abs(X - self.predict(X))

    @abstractmethod
    def anomaly_score(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        """返回 (n_samples,) 异常分数，越大越异常."""

    def threshold(self, alpha: float = 0.95) -> float:
        """基于训练残差的分位数阈值."""
        if self._train_scores_ is None:
            raise RuntimeError("模型未训练，缺少 _train_scores_")
        return float(np.quantile(self._train_scores_, alpha))

    def save(self, path: str | Path | None = None):
        path = Path(path) if path else _SAVE_DIR / f"{type(self).__name__}.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path):
        return joblib.load(path)


@cache
def load_detector_config(name: str) -> dict:
    cfg = yaml.safe_load(_CONFIG_PATH.read_text(encoding="utf-8"))
    if name not in cfg:
        raise KeyError(f"未知检测器: {name}，可选: {list(cfg.keys())}")
    return cfg[name]
