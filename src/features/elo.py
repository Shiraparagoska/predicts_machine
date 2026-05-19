from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import load_config


def elo_win_prob(elo_a: float, elo_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))


def compute_elo_history(fights: pd.DataFrame) -> pd.DataFrame:
    """Add elo_a, elo_b columns (pre-fight ratings)."""
    cfg = load_config()
    initial = cfg["elo"]["initial_rating"]
    k = cfg["elo"]["k_factor"]

    ratings: dict[tuple[str, str], float] = {}
    elo_a_list: list[float] = []
    elo_b_list: list[float] = []

    for _, row in fights.iterrows():
        wc = str(row["weight_class"])
        fa, fb = row["fighter_a"], row["fighter_b"]
        ra = ratings.get((wc, fa), initial)
        rb = ratings.get((wc, fb), initial)
        elo_a_list.append(ra)
        elo_b_list.append(rb)

        pa = elo_win_prob(ra, rb)
        score_a = 1.0 if row["winner_a"] == 1 else 0.0
        ratings[(wc, fa)] = ra + k * (score_a - pa)
        ratings[(wc, fb)] = rb + k * ((1 - score_a) - (1 - pa))

    out = fights.copy()
    out["elo_a"] = elo_a_list
    out["elo_b"] = elo_b_list
    return out


def expected_score_table(fights: pd.DataFrame) -> pd.DataFrame:
    out = fights.copy()
    out["elo_prob_a"] = [
        elo_win_prob(a, b) for a, b in zip(out["elo_a"], out["elo_b"], strict=True)
    ]
    return out
