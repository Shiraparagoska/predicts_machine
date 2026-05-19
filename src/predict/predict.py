from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import load_config, project_root
from src.features.elo import elo_win_prob
from src.predict.feature_builder import build_matchup_row


class FightPredictor:
    def __init__(self, models_dir: Path | None = None) -> None:
        cfg = load_config()
        self.models_dir = models_dir or project_root() / cfg["paths"]["models_dir"]
        self.model = joblib.load(self.models_dir / "lgbm.pkl")
        self.calibrator = joblib.load(self.models_dir / "calibrator.pkl")
        self.te = joblib.load(self.models_dir / "weight_class_te.pkl")
        with (self.models_dir / "feature_config.json").open(encoding="utf-8") as f:
            self.feature_cols = json.load(f)["feature_columns"]

        proc = project_root() / cfg["paths"]["processed_dir"]
        self.fights = pd.read_parquet(proc / "fights.parquet")
        self.fighters = pd.read_parquet(proc / "fighters.parquet")
        self.fight_stats = pd.read_parquet(proc / "fight_stats.parquet")

    def predict(
        self,
        fighter_a: str,
        fighter_b: str,
        weight_class: str = "Middleweight",
        is_title: bool = False,
        num_rounds: int = 3,
        as_of_date: pd.Timestamp | None = None,
    ) -> dict:
        as_of = as_of_date or pd.Timestamp.now().normalize()
        wc_te = self.te["weight_class_rates"].get(weight_class, self.te["global_rate"])

        X, meta = build_matchup_row(
            self.fights,
            self.fight_stats,
            self.fighters,
            fighter_a,
            fighter_b,
            weight_class,
            is_title,
            num_rounds,
            as_of,
            wc_te,
        )

        raw = float(self.model.predict_proba(X)[0, 1])
        X_swap = X.copy()
        for c in X.columns:
            if c.startswith("diff_"):
                X_swap[c] = -X_swap[c]
        raw_swap = float(self.model.predict_proba(X_swap)[0, 1])
        cal = float(self.calibrator.predict(np.array([raw]))[0])
        cal_swap = float(self.calibrator.predict(np.array([raw_swap]))[0])
        prob_a = (cal + (1.0 - cal_swap)) / 2.0

        elo_a = float(meta["elo_a"].iloc[0])
        elo_b = float(meta["elo_b"].iloc[0])

        return {
            "prob_a": prob_a,
            "prob_b": 1.0 - prob_a,
            "prob_a_raw": raw,
            "elo_prob_a": elo_win_prob(elo_a, elo_b),
            "feature_row": X,
            "meta": meta,
        }

    @staticmethod
    def implied_probs(odds_a: float, odds_b: float) -> tuple[float, float]:
        ia, ib = 1.0 / odds_a, 1.0 / odds_b
        s = ia + ib
        return ia / s, ib / s

    def list_fighters(self) -> list[str]:
        names = set(self.fights["fighter_a"]) | set(self.fights["fighter_b"])
        return sorted(names)

    def list_weight_classes(self) -> list[str]:
        return sorted(self.fights["weight_class"].dropna().unique())
