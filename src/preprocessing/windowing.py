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
    X = np.lib.stride_tricks.sliding_window_view(
        data[: n_windows + input_window - 1], input_window, axis=0
    )
    X = X.transpose(0, 2, 1)
    y_horizons = np.array(
        [data[i + input_window : i + input_window + horizon] for i in range(n_windows)]
    )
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
        x_lags = exog[i : i + n_lags].ravel()
        y_lags = endog[i : i + n_lags].ravel()
        X_list.append(np.concatenate([x_lags, y_lags]))
    y_out = np.array([endog[i + n_lags : i + n_lags + horizon].ravel() for i in range(n_windows)])
    return np.array(X_list), y_out
