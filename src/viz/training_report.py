from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.train.metrics import evaluate_probs


def generate_training_report(
    oof: pd.DataFrame,
    fold_metrics: list[dict],
    out_dir: Path,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if fold_metrics:
        years = [m["val_year"] for m in fold_metrics]
        ll = [m["lgbm"]["log_loss"] for m in fold_metrics]
        ll_elo = [m["elo"]["log_loss"] for m in fold_metrics]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(years, ll, marker="o", label="LightGBM")
        ax.plot(years, ll_elo, marker="s", label="Elo")
        ax.set_xlabel("Validation year")
        ax.set_ylabel("Log loss")
        ax.set_title("Walk-forward log loss")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "log_loss_by_year.png", dpi=150)
        plt.close(fig)

    proba = oof["cal_prob"].values
    y = oof["y_true"].values
    bins = np.linspace(0, 1, 11)
    bin_ids = np.digitize(proba, bins) - 1
    mean_pred, mean_true = [], []
    for b in range(10):
        mask = bin_ids == b
        if mask.sum() < 5:
            continue
        mean_pred.append(proba[mask].mean())
        mean_true.append(y[mask].mean())
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.scatter(mean_pred, mean_true)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Observed")
    ax.set_title("Calibration (OOF)")
    fig.tight_layout()
    fig.savefig(out_dir / "calibration.png", dpi=150)
    plt.close(fig)

    metrics_path = out_dir / "summary.txt"
    with metrics_path.open("w", encoding="utf-8") as f:
        f.write(f"OOF calibrated: {evaluate_probs(y, proba)}\n")
        for m in fold_metrics:
            f.write(f"\nYear {m['val_year']}: LGBM={m['lgbm']}, Elo={m['elo']}\n")
