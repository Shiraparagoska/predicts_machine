from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class ProbabilityCalibrator:
    """Platt scaling on logit of raw probabilities."""

    def __init__(self) -> None:
        self.model = LogisticRegression(max_iter=1000)

    def fit(self, proba: np.ndarray, y: np.ndarray) -> None:
        eps = 1e-6
        p = np.clip(proba, eps, 1 - eps)
        logit = np.log(p / (1 - p)).reshape(-1, 1)
        self.model.fit(logit, y)

    def predict(self, proba: np.ndarray) -> np.ndarray:
        eps = 1e-6
        p = np.clip(proba, eps, 1 - eps)
        logit = np.log(p / (1 - p)).reshape(-1, 1)
        return self.model.predict_proba(logit)[:, 1]


class IsotonicCalibrator:
    def __init__(self) -> None:
        self.model = IsotonicRegression(out_of_bounds="clip")

    def fit(self, proba: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(proba, y)

    def predict(self, proba: np.ndarray) -> np.ndarray:
        return self.model.predict(proba)
