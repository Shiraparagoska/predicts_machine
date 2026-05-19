from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import load_config, project_root
from src.features.elo import elo_win_prob
from src.train.augment import swap_augment
from src.train.calibrate import ProbabilityCalibrator
from src.train.metrics import evaluate_probs
from src.train.walk_forward import temporal_folds
from src.viz.training_report import generate_training_report


def _fit_weight_class_te(train: pd.DataFrame, val: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rates = train.groupby("weight_class")["y"].mean().to_dict()
    global_rate = train["y"].mean()
    for df in (train, val):
        df["weight_class_te"] = df["weight_class"].map(rates).fillna(global_rate)
    return train, val


def train_and_evaluate(features: pd.DataFrame | None = None) -> dict:
    cfg = load_config()
    root = project_root()
    proc = root / cfg["paths"]["processed_dir"]
    models_dir = root / cfg["paths"]["models_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)

    if features is None:
        features = pd.read_parquet(proc / "fight_features.parquet")

    feature_cols = (
        cfg["features"]["diff_columns"] + cfg["features"]["context_columns"]
    )
    val_years = cfg["training"]["walk_forward_val_years"]
    lgbm_params = cfg["model"]["lgbm_params"]

    fold_metrics: list[dict] = []
    oof_parts: list[pd.DataFrame] = []

    for train_df, val_df in temporal_folds(features, val_years):
        tr, va = train_df.copy(), val_df.copy()
        tr, va = _fit_weight_class_te(tr, va)
        tr_aug = swap_augment(tr)

        X_tr = tr_aug[feature_cols]
        y_tr = tr_aug["y"]
        X_va = va[feature_cols]
        y_va = va["y"].values

        model = lgb.LGBMClassifier(**lgbm_params)
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )

        raw = model.predict_proba(X_va)[:, 1]
        elo_p = [elo_win_prob(a, b) for a, b in zip(va["elo_a"], va["elo_b"], strict=True)]

        fold_metrics.append(
            {
                "val_year": int(va["fight_year"].iloc[0]),
                "lgbm": evaluate_probs(y_va, raw),
                "elo": evaluate_probs(y_va, np.array(elo_p)),
            }
        )
        oof_parts.append(
            va.assign(raw_prob=raw, elo_prob=elo_p, y_true=y_va)
        )

    oof = pd.concat(oof_parts, ignore_index=True)
    calib_year = cfg["training"]["calibrate_on_year"]
    cal_train = oof[oof["fight_year"] < calib_year]
    cal_hold = oof[oof["fight_year"] >= calib_year]
    if cal_train.empty:
        cal_train = oof
        cal_hold = oof

    calibrator = ProbabilityCalibrator()
    calibrator.fit(cal_train["raw_prob"].values, cal_train["y_true"].values)
    oof["cal_prob"] = calibrator.predict(oof["raw_prob"].values)

    # Final model on all data (with TE from full history)
    full = features.copy()
    rates = full.groupby("weight_class")["y"].mean().to_dict()
    global_rate = full["y"].mean()
    full["weight_class_te"] = full["weight_class"].map(rates).fillna(global_rate)
    full_aug = swap_augment(full)
    final_model = lgb.LGBMClassifier(**lgbm_params)
    final_model.fit(full_aug[feature_cols], full_aug["y"])

    joblib.dump(final_model, models_dir / "lgbm.pkl")
    joblib.dump(calibrator, models_dir / "calibrator.pkl")
    joblib.dump(
        {"weight_class_rates": rates, "global_rate": global_rate},
        models_dir / "weight_class_te.pkl",
    )

    summary = {
        "fold_metrics": fold_metrics,
        "oof_calibrated": evaluate_probs(oof["y_true"].values, oof["cal_prob"].values),
        "feature_columns": feature_cols,
    }
    with (models_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    generate_training_report(oof, fold_metrics, root / cfg["paths"]["outputs_dir"] / "training")
    return summary
