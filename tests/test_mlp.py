import numpy as np
import pytest
from src.models.mlp import MLPDetector


@pytest.fixture
def toy_features():
    rng = np.random.default_rng(42)
    n = 500
    power = np.linspace(100, 260, n) + rng.normal(0, 5, n)
    afq = power * 0.8 + rng.normal(0, 2, n)
    fqg = power * 0.05 + rng.normal(0, 0.5, n)
    ctd = 15 + np.sin(np.linspace(0, 4 * np.pi, n)) + rng.normal(0, 0.5, n)
    rhum = 60 + 10 * np.sin(np.linspace(0, 2 * np.pi, n)) + rng.normal(0, 2, n)
    ctim = 20 + 5 * np.sin(np.linspace(0, 2 * np.pi, n)) + rng.normal(0, 1, n)
    return np.column_stack([power, afq, fqg, ctd, rhum, ctim]).astype(np.float32)


@pytest.fixture
def toy_temperatures(toy_features):
    rng = np.random.default_rng(42)
    power = toy_features[:, 0]
    temps = np.column_stack([power * 0.5 + 500 + rng.normal(0, 2, len(power)) for _ in range(10)])
    return temps.astype(np.float32)


@pytest.fixture
def fitted_detector(toy_features, toy_temperatures):
    d = MLPDetector(hidden=(32, 16), max_epochs=20, batch_size=128)
    d.fit(toy_features, toy_temperatures)
    return d


def test_fit_stores_attributes(fitted_detector):
    assert fitted_detector.model is not None
    assert hasattr(fitted_detector, "scaler_X")
    assert hasattr(fitted_detector, "scaler_Y")
    assert fitted_detector.n_outputs == 10


def test_fit_requires_y(toy_features):
    d = MLPDetector()
    with pytest.raises(ValueError, match="需要 y"):
        d.fit(toy_features)


def test_predict_shape(fitted_detector, toy_features):
    Y_pred = fitted_detector.predict(toy_features[:10])
    assert Y_pred.shape == (10, 10)


def test_anomaly_score_requires_y(fitted_detector, toy_features):
    with pytest.raises(ValueError, match="需要 y"):
        fitted_detector.anomaly_score(toy_features)


def test_anomaly_score_shape(fitted_detector, toy_features, toy_temperatures):
    scores = fitted_detector.anomaly_score(toy_features, toy_temperatures)
    assert scores.shape == (len(toy_features),)
    assert np.all(scores >= 0)


def test_residual_requires_y(fitted_detector, toy_features):
    with pytest.raises(ValueError, match="需要 y"):
        fitted_detector.residual(toy_features)


def test_residual_shape(fitted_detector, toy_features, toy_temperatures):
    resid = fitted_detector.residual(toy_features, toy_temperatures)
    assert resid.shape == (len(toy_features), 10)
    assert np.all(resid >= 0)


def test_abnormal_scores_higher():
    rng = np.random.default_rng(42)
    n = 300
    power = np.linspace(100, 260, n) + rng.normal(0, 5, n)
    afq = power * 0.8 + rng.normal(0, 2, n)
    fqg = power * 0.05 + rng.normal(0, 0.5, n)
    ctd = 15 + rng.normal(0, 0.5, n)
    rhum = 60 + rng.normal(0, 2, n)
    ctim = 20 + rng.normal(0, 1, n)
    X = np.column_stack([power, afq, fqg, ctd, rhum, ctim]).astype(np.float32)
    temps = np.column_stack([power * 0.5 + 500 + rng.normal(0, 2, n) for _ in range(5)]).astype(
        np.float32
    )

    abnormal_temps = temps.copy()
    abnormal_temps[::3, 0] += 50

    d = MLPDetector(hidden=(16,), max_epochs=15, batch_size=128)
    d.fit(X, temps)
    scores_n = d.anomaly_score(X, temps)
    scores_a = d.anomaly_score(X, abnormal_temps)
    assert scores_a.mean() > scores_n.mean() + 0.5


def test_inherits_base(fitted_detector):
    from src.models.base import BaseDetector

    assert isinstance(fitted_detector, BaseDetector)


def test_config_loading():
    d = MLPDetector.from_config()
    assert d.hidden == (128, 64)
    assert d.dropout == 0.2
    assert len(d.feature_cols) == 6
