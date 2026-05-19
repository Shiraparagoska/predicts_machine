from __future__ import annotations

import pandas as pd


def clean_fights(df: pd.DataFrame, min_year: int = 2015) -> pd.DataFrame:
    out = df.copy()
    out = out.dropna(subset=["fight_date", "fighter_a", "fighter_b"])
    out = out[out["fighter_a"] != out["fighter_b"]]
    out = out[out["fight_date"].dt.year >= min_year]
    out = out.dropna(subset=["winner_a"])
    out = out.sort_values("fight_date").reset_index(drop=True)
    out["is_title"] = out["is_title"].fillna(False).astype(bool)
    out["is_5_rounds"] = (out["num_rounds"] >= 5).astype(int)
    return out


def clean_fighters(fights: pd.DataFrame) -> pd.DataFrame:
    records: list[dict] = []
    for side, prefix in [("a", "fighter_a"), ("b", "fighter_b")]:
        sub = fights[[prefix, f"{side}_age", f"{side}_height_cm", f"{side}_reach_cm"]].copy()
        sub.columns = ["name", "age", "height_cm", "reach_cm"]
        sub["side"] = side
        records.append(sub)
    long = pd.concat(records, ignore_index=True)
    long = long.dropna(subset=["name"])
    agg = (
        long.sort_values("name")
        .groupby("name", as_index=False)
        .agg(
            {
                "age": "last",
                "height_cm": "last",
                "reach_cm": "last",
            }
        )
    )
    agg["fighter_id"] = agg["name"].str.lower().str.replace(" ", "_")
    return agg


def clean_fight_stats(fights: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for side in ("a", "b"):
        fighter_col = "fighter_a" if side == "a" else "fighter_b"
        stat_cols = [
            c
            for c in fights.columns
            if c.startswith(f"{side}_") and c not in (f"{side}_age", f"{side}_height_cm", f"{side}_reach_cm")
        ]
        sub = fights[["fight_id", "fight_date", fighter_col, "fight_minutes", "winner_a"] + stat_cols].copy()
        sub = sub.rename(columns={fighter_col: "fighter_name", "winner_a": "winner_is_a"})
        sub["corner"] = side
        sub["won"] = ((side == "a") & (sub["winner_is_a"] == 1)) | (
            (side == "b") & (sub["winner_is_a"] == 0)
        )
        sub = sub.rename(columns={c: c.replace(f"{side}_", "") for c in stat_cols})
        rows.append(sub)
    return pd.concat(rows, ignore_index=True)
