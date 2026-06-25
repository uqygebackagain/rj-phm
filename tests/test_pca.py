"""PCADetector 测试"""

import numpy as np
import pytest
from src.models.pca import PCADetector


@pytest.fixture
def toy_data():
    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, (200, 5))
    X[::20] += 5  # 注入周期性异常
    return X.astype(np.float64)


@pytest.fixture
def fitted_detector(toy_data):
    d = PCADetector(n_components=0.95)
    d.fit(toy_data)
    return d


def test_fit_stores_attributes(fitted_detector):
    assert hasattr(fitted_detector, "scaler_")
    assert hasattr(fitted_detector, "pca_")
    assert hasattr(fitted_detector, "eigenvalues_")
    assert fitted_detector.pca_.n_components_ <= 5


def test_fit_requires_float():
    d = PCADetector()
    X_int = np.array([[1, 2], [3, 4]], dtype=np.int32)
    with pytest.raises(ValueError, match="浮点"):
        d.fit(X_int)


def test_predict_shape(fitted_detector):
    X_new = np.random.randn(10, 5)
    pred = fitted_detector.predict(X_new)
    assert pred.shape == (10, 5)


def test_predict_reduces_noise():
    """PCA 预测应接近原始值（低噪声数据应高重构精度）。"""
    rng = np.random.default_rng(42)
    X = rng.normal(0, 0.1, (500, 3))
    d = PCADetector(n_components=2)
    d.fit(X)
    pred = d.predict(X[:100])
    mse = np.mean((X[:100] - pred) ** 2)
    assert mse < 0.1  # 低噪声 = 高重构质量


def test_anomaly_score_is_t2(fitted_detector, toy_data):
    scores = fitted_detector.anomaly_score(toy_data[:10])
    assert scores.shape == (10,)
    assert np.all(scores >= 0)


def test_residual_is_spe(fitted_detector, toy_data):
    resid = fitted_detector.residual(toy_data[:10])
    assert resid.shape == (10,)
    assert np.all(resid >= 0)


def test_abnormal_scores_higher():
    """异常样本的 T² 分数应显著高于正常样本。"""
    rng = np.random.default_rng(42)
    normal = rng.normal(0, 0.5, (200, 5))
    abnormal = rng.normal(0, 0.5, (50, 5))
    abnormal[:, 0] += 6  # 第一个特征偏离 6σ
    d = PCADetector(n_components=2)
    d.fit(normal)
    scores_n = d.anomaly_score(normal)
    scores_a = d.anomaly_score(abnormal)
    assert scores_a.mean() > scores_n.mean() + 0.5


def test_inherits_base(fitted_detector):
    from src.models.base import BaseDetector

    assert isinstance(fitted_detector, BaseDetector)


def test_config_loading():
    d = PCADetector()
    assert d.n_components == 0.95
    assert d.ols_correction is True


def test_pca_n_components_int():
    d = PCADetector(n_components=3)
    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, (200, 10))
    d.fit(X)
    assert d.pca_.n_components_ == 3


def test_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, (100, 4))
    d = PCADetector()
    d.fit(X)
    path = tmp_path / "pca.pkl"
    d.save(path)
    d2 = PCADetector.load(path)
    assert d2.pca_.n_components_ == d.pca_.n_components_
    np.testing.assert_array_almost_equal(d2.predict(X), d.predict(X))
