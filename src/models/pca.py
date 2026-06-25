import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

from src.models.base import BaseDetector, load_detector_config


class PCADetector(BaseDetector):
    def __init__(
        self,
        n_components: float | int = 0.95,
        ols_correction: bool = True,
    ):
        super().__init__()
        self.n_components = n_components
        self.ols_correction = ols_correction

    @classmethod
    def from_config(cls) -> "PCADetector":
        cfg = load_detector_config("pca")
        return cls(**cfg)

    def fit(self, X: np.ndarray, y: np.ndarray | None = None):
        if not np.issubdtype(X.dtype, np.floating):
            raise ValueError(f"X 需要浮点类型，传入: {X.dtype}")
        if self.ols_correction and y is not None:
            self.lr_ = LinearRegression()
            self.lr_.fit(y, X)
            X = X - self.lr_.predict(y)

        self.scaler_ = StandardScaler()
        Xs = self.scaler_.fit_transform(X)

        self.pca_ = PCA(n_components=self.n_components)
        self.pca_.fit(Xs)

        self.eigenvalues_ = self.pca_.explained_variance_

        self._train_scores_ = self.anomaly_score(X)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.ols_correction and hasattr(self, "lr_") and self.lr_ is not None:
            if X.ndim == 2 and X.shape[1] == self.lr_.coef_.shape[0] + 1:
                X_raw = X[:, 1:]
            else:
                X_raw = X
            X = X_raw
        Xs = self.scaler_.transform(X)
        recon = self.pca_.inverse_transform(self.pca_.transform(Xs))
        return self.scaler_.inverse_transform(recon)

    def anomaly_score(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        Xs = self.scaler_.transform(X)
        scores = self.pca_.transform(Xs)
        return np.sum(scores**2 / self.eigenvalues_, axis=1)

    def residual(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        Xs = self.scaler_.transform(X)
        recon = self.pca_.inverse_transform(self.pca_.transform(Xs))
        return np.sum((Xs - recon) ** 2, axis=1)
