from __future__ import annotations

import pandas as pd

from src.config import load_config


def swap_augment(df: pd.DataFrame) -> pd.DataFrame:
    """Duplicate rows swapping A/B and inverting diffs and label."""
    cfg = load_config()
    diff_cols = cfg["features"]["diff_columns"]

    swapped = df.copy()
    swapped["y"] = 1 - swapped["y"]
    for c in diff_cols:
        if c in swapped.columns:
            swapped[c] = -swapped[c]
    if "elo_a" in swapped.columns and "elo_b" in swapped.columns:
        swapped["elo_a"], swapped["elo_b"] = swapped["elo_b"], swapped["elo_a"]
    if "fighter_a" in swapped.columns:
        swapped["fighter_a"], swapped["fighter_b"] = (
            swapped["fighter_b"],
            swapped["fighter_a"],
        )
    return pd.concat([df, swapped], ignore_index=True)
