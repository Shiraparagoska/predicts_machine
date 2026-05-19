from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class Fold:
    train_years: list[int]
    val_year: int


def temporal_folds(df: pd.DataFrame, val_years: list[int]) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    folds = []
    all_years = sorted(df["fight_year"].unique())
    for vy in val_years:
        if vy not in all_years:
            continue
        train = df[df["fight_year"] < vy]
        val = df[df["fight_year"] == vy]
        if len(train) and len(val):
            folds.append((train, val))
    return folds
