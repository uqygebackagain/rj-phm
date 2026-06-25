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
    rmse = np.sqrt(np.mean(residuals**2, axis=0))
    ss_res = np.sum(residuals**2, axis=0)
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
