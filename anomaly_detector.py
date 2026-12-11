# anomaly_detector.py
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None

_BaseModule = nn.Module if nn is not None else object


class BoxPlotIsolationForest:
    """BS-iForest (Chen et al., 2023): 1.5*IQR box-plot inlier isolation strictly on Legit rows."""

    def __init__(self, n_estimators: int = 150, random_state: int = 42, iqr_factor: float = 1.5) -> None:
        self.n_estimators = int(n_estimators)
        self.random_state = int(random_state)
        self.iqr_factor = float(iqr_factor)
        self.model = IsolationForest(n_estimators=self.n_estimators, contamination="auto", random_state=self.random_state, n_jobs=1)

    def fit(self, X_legit: np.ndarray) -> "BoxPlotIsolationForest":
        X = np.asarray(X_legit, dtype=float)
        if len(X) >= 12:
            q1 = np.percentile(X, 25, axis=0)
            q3 = np.percentile(X, 75, axis=0)
            iqr = np.maximum(q3 - q1, 1e-6)
            lower = q1 - self.iqr_factor * iqr
            upper = q3 + self.iqr_factor * iqr
            violations = np.sum((X < lower) | (X > upper), axis=1)
            mask = violations <= 1
            if int(mask.sum()) >= max(8, int(0.60 * len(X))):
                X_core = X[mask]
            else:
                keep = max(8, int(0.75 * len(X)))
                X_core = X[np.argsort(violations)[:keep]]
        else:
            X_core = X
        self.model.fit(X_core)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return self.model.decision_function(np.asarray(X, dtype=float))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(np.asarray(X, dtype=float))


class HybridIForestLOF:
    """Hybrid Isolation Forest + Local Outlier Factor (novelty=True) zero-day anomaly detector."""

    def __init__(self, n_estimators: int = 150, n_neighbors: int = 15, random_state: int = 42) -> None:
        self.n_estimators = int(n_estimators)
        self.n_neighbors = int(n_neighbors)
        self.random_state = int(random_state)
        self.scaler = StandardScaler()
        self.iforest = IsolationForest(n_estimators=self.n_estimators, contamination="auto", random_state=self.random_state, n_jobs=1)
        self.lof = None

    def fit(self, X_legit: np.ndarray) -> "HybridIForestLOF":
        X = self.scaler.fit_transform(np.asarray(X_legit, dtype=float))
        self.iforest.fit(X)
        k = max(2, min(self.n_neighbors, len(X) - 1))
        self.lof = LocalOutlierFactor(n_neighbors=k, novelty=True, contamination="auto")
        self.lof.fit(X)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(np.asarray(X, dtype=float))
        if_score = self.iforest.decision_function(Xs)
        lof_score = self.lof.decision_function(Xs) if self.lof is not None else if_score
        return 0.55 * if_score + 0.45 * lof_score

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        return np.where(scores < 0.0, -1, 1)


class WirelessBehavioralAutoencoder(_BaseModule):
    def __init__(self, sequence_length=10, feature_dimension=4):
        super(WirelessBehavioralAutoencoder, self).__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(sequence_length * feature_dimension, 32),
            nn.ReLU(),
            nn.Linear(32, 8),
            nn.ReLU()
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(8, 32),
            nn.ReLU(),
            nn.Linear(32, sequence_length * feature_dimension),
            nn.Tanh()
        )

    def forward(self, x):
        batch_size = x.size(0)
        flat_x = x.view(batch_size, -1)
        latent = self.encoder(flat_x)
        reconstruction = self.decoder(latent)
        return reconstruction.view(x.shape)

def calculate_anomaly_reconstruction_error(model, sequence_tensor, threshold=0.15):
    model.eval()
    with torch.no_grad():
        reconstructed = model(sequence_tensor)
        loss = torch.mean((sequence_tensor - reconstructed) ** 2).item()
        
    is_malicious = loss > threshold
    return is_malicious, loss