import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from src.models.base import BaseDetector, load_detector_config

DEFAULT_FEATURE_COLS = [
    "RJDCS.G2_DWATT",
    "RJDCS.G2_AFQ",
    "RJDCS.G2_FQG",
    "RJDCS.G2_CTD",
    "RJDCS.G2_RHUM",
    "RJDCS.G2_CTIM",
]


class _TemperaturePredictor(nn.Module):
    def __init__(self, n_inputs=6, hidden=(128, 64), n_outputs=31, dropout=0.2):
        super().__init__()
        layers = []
        prev = n_inputs
        for h in hidden:
            layers.extend(
                [
                    nn.Linear(prev, h),
                    nn.BatchNorm1d(h),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            prev = h
        layers.append(nn.Linear(prev, n_outputs))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class MLPDetector(BaseDetector):
    def __init__(
        self,
        hidden=(128, 64),
        dropout=0.2,
        feature_cols=None,
        lr=1e-3,
        batch_size=8192,
        max_epochs=200,
        patience=10,
        random_seed=42,
        device=None,
    ):
        super().__init__()
        self.hidden = tuple(hidden)
        self.dropout = dropout
        self.feature_cols = list(feature_cols or DEFAULT_FEATURE_COLS)
        self.lr = lr
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.random_seed = random_seed
        self.device = device or torch.device("cpu")

        self.n_inputs = len(self.feature_cols)
        self.n_outputs: int | None = None
        self.sensor_names: list[str] | None = None
        self.model: nn.Module | None = None
        self.scaler_X = StandardScaler()
        self.scaler_Y = StandardScaler()
        self.train_history_: list[tuple[int, float, float]] = []
        self.best_val_loss_: float | None = None
        self.convergence_epoch_: int | None = None

    @classmethod
    def from_config(cls) -> "MLPDetector":
        cfg = load_detector_config("mlp")
        feature_cols = cfg.pop("feature_cols", None)
        return cls(feature_cols=feature_cols, **cfg)

    def _build_network(self):
        self.model = _TemperaturePredictor(
            n_inputs=self.n_inputs,
            hidden=self.hidden,
            n_outputs=self.n_outputs or 31,
            dropout=self.dropout,
        ).to(self.device)

    def fit(self, X: np.ndarray, y: np.ndarray | None = None, verbose=False):
        if y is None:
            raise ValueError("MLPDetector 需要 y（目标温度矩阵）")

        n_features = X.shape[1]
        self.n_outputs = y.shape[1]

        Xs = self.scaler_X.fit_transform(X).astype(np.float32)
        Ys = self.scaler_Y.fit_transform(y).astype(np.float32)

        n_total = len(Xs)
        perm = np.random.RandomState(self.random_seed).permutation(n_total)
        split = int(n_total * 0.8)
        idx_train = perm[:split]
        idx_val = perm[split:]

        self._build_network()
        assert self.model is not None
        criterion = nn.MSELoss()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6
        )

        train_loader = self._make_loader(Xs[idx_train], Ys[idx_train], shuffle=True)
        val_loader = self._make_loader(Xs[idx_val], Ys[idx_val], shuffle=False)

        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None
        best_epoch = 0
        self.train_history_ = []

        for epoch in range(1, self.max_epochs + 1):
            self.model.train()
            train_loss = 0.0
            for xb, yb in train_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self.model(xb), yb)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(xb)

            self.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(self.device), yb.to(self.device)
                    loss = criterion(self.model(xb), yb)
                    val_loss += loss.item() * len(xb)

            train_loss /= len(idx_train)
            val_loss /= len(idx_val)
            scheduler.step(val_loss)

            self.train_history_.append((epoch, float(train_loss), float(val_loss)))

            if verbose and (epoch % 10 == 0 or epoch == self.max_epochs):
                print(
                    f"  epoch {epoch:3d}/{self.max_epochs}  "
                    f"train={train_loss:.6f}  val={val_loss:.6f}  "
                    f"best={best_val_loss:.6f}  patience={patience_counter}",
                    flush=True,
                )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= self.patience:
                break

        assert best_state is not None, "训练未产生有效模型"
        self.model.load_state_dict(best_state)
        self.model.eval()
        self.best_val_loss_ = float(best_val_loss)
        self.convergence_epoch_ = best_epoch

        self._train_scores_ = self.anomaly_score(X, y)
        return self

    def _make_loader(self, X, Y, shuffle=False):
        import torch.utils.data as data

        ds = data.TensorDataset(
            torch.from_numpy(X),
            torch.from_numpy(Y),
        )
        return data.DataLoader(ds, batch_size=self.batch_size, shuffle=shuffle)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("模型未训练，请先调用 fit()")
        self.model.eval()
        Xs = self.scaler_X.transform(X).astype(np.float32)  # pyright: ignore[reportAttributeAccessIssue]
        with torch.no_grad():
            Ys = self.model(torch.from_numpy(Xs).to(self.device)).cpu().numpy()
        return self.scaler_Y.inverse_transform(Ys)

    def anomaly_score(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        if y is None:
            raise ValueError("MLPDetector.anomaly_score 需要 y（目标温度）")
        Y_pred = self.predict(X)
        return np.mean((y - Y_pred) ** 2, axis=1)

    def residual(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        if y is None:
            raise ValueError("MLPDetector.residual 需要 y（目标温度）")
        Y_pred = self.predict(X)
        return np.abs(y - Y_pred)

    def __getstate__(self):
        state = self.__dict__.copy()
        if self.model is not None:
            state["_torch_state_dict"] = {k: v.cpu() for k, v in self.model.state_dict().items()}
            state["_model_config"] = {
                "n_inputs": self.n_inputs,
                "n_outputs": self.n_outputs,
                "hidden": self.hidden,
                "dropout": self.dropout,
            }
            state["model"] = None
        return state

    def __setstate__(self, state):
        for k, v in state.items():
            super().__setattr__(k, v)
        if state.get("_torch_state_dict") is not None:
            self._build_network()
            assert self.model is not None
            self.model.load_state_dict(state["_torch_state_dict"])
            self.model.eval()
            self.model.to(self.device)
            self._torch_state_dict = None  # pyright: ignore[reportAttributeAccessIssue]
            self._model_config = None  # pyright: ignore[reportAttributeAccessIssue]
