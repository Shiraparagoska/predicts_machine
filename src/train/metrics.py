from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss


def evaluate_probs(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    proba = np.clip(proba, 1e-6, 1 - 1e-6)
    return {
        "log_loss": float(log_loss(y_true, proba)),
        "brier": float(brier_score_loss(y_true, proba)),
        "accuracy": float(((proba >= 0.5) == y_true).mean()),
    }
