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
