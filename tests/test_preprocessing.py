"""scalers + windowing 测试"""

import numpy as np
import pytest
from src.preprocessing.scalers import create_scaler
from src.preprocessing.windowing import create_sequences, create_narx_sequences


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
    assert 0 <= Xt.min() + 0.01
    assert abs(Xt.max() - 1.0) < 0.01


def test_invalid_method():
    X = np.random.randn(10, 3)
    with pytest.raises(ValueError, match="未知缩放方法"):
        create_scaler(X, method="invalid")


def test_create_sequences():
    data = np.arange(20).reshape(20, 1).astype(float)
    X, y = create_sequences(data, input_window=3, horizon=1)
    assert X.shape == (17, 3, 1)
    assert y.shape == (17, 1)
    assert X[0, -1, 0] == 2.0
    assert y[0, 0] == 3.0


def test_create_sequences_horizon():
    data = np.arange(30).reshape(30, 1).astype(float)
    X, y = create_sequences(data, input_window=5, horizon=3)
    assert X.shape == (23, 5, 1)
    assert y.shape == (23, 3, 1)


def test_create_narx_sequences():
    exog = np.random.randn(100, 3)
    endog = np.random.randn(100, 5)
    X, y = create_narx_sequences(exog, endog, n_lags=4, horizon=1)
    assert X.shape == (96, 3 * 4 + 5 * 4)
    assert y.shape == (96, 5)
