"""BaseDetector 接口契约测试"""

import numpy as np
import pytest
from src.models.base import BaseDetector


class ConcreteDetector(BaseDetector):
    def fit(self, X, y=None):
        self.fitted_ = True
        self._train_scores_ = self.anomaly_score(X)
        return self

    def predict(self, X):
        return np.zeros_like(X)

    def anomaly_score(self, X):
        return np.zeros(len(X))


def test_cannot_instantiate_abstract():
    with pytest.raises(TypeError):
        BaseDetector()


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
