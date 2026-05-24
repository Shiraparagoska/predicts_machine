from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config, project_root
from src.features.elo import compute_elo_history
from src.features.rolling import build_fighter_snapshots


def _snap_for_side(fights: pd.DataFrame, snaps: pd.DataFrame, side: str) -> pd.DataFrame:
    fighter_col = "fighter_a" if side == "a" else "fighter_b"
    merged = fights[["fight_id", fighter_col]].merge(
        snaps,
        left_on=["fight_id", fighter_col],
        right_on=["fight_id", "fighter_name"],
        how="left",
    )
    prefix = f"{side}_"
    keep = [
        "wins",
        "losses",
        "total_fights",
        "win_streak",
        "win_rate_career",
        "win_rate_last5",
        "sig_str_land_per_min",
        "sig_str_acc",
        "sig_str_absorbed_per_min",
        "knockdowns_per_min",
        "td_avg",
        "td_acc",
        "td_def",
        "sub_att_per15",
        "control_time_per_min",
        "ko_win_rate",
        "sub_win_rate",
        "striker_score",
        "grappler_score",
        "layoff_days",
        "age",
    ]
    out = merged[["fight_id"] + keep].copy()
    out.columns = ["fight_id"] + [prefix + c for c in keep]
    return out


def build_fight_features(
    fights: pd.DataFrame,
    fight_stats: pd.DataFrame,
    fighters: pd.DataFrame,
    processed_dir: Path | None = None,
) -> pd.DataFrame:
    cfg = load_config()
    diff_cols = cfg["features"]["diff_columns"]
    context_cols = cfg["features"]["context_columns"]

    fights = compute_elo_history(fights)
    # ETL stores static fight-card ages; snapshots carry point-in-time ages.
    fights = fights.drop(columns=[c for c in ("a_age", "b_age") if c in fights.columns])
    snaps = build_fighter_snapshots(fight_stats, fights)

    sa = _snap_for_side(fights, snaps, "a")
    sb = _snap_for_side(fights, snaps, "b")
    base = fights.merge(sa, on="fight_id").merge(sb, on="fight_id")

    # Physical attrs from fighters table (static fallback)
    fa = fighters.rename(
        columns={
            "name": "fighter_a",
            "height_cm": "a_height_cm_phys",
            "reach_cm": "a_reach_cm_phys",
            "age": "a_age_phys",
        }
    )[["fighter_a", "a_height_cm_phys", "a_reach_cm_phys", "a_age_phys"]]
    fb = fighters.rename(
        columns={
            "name": "fighter_b",
            "height_cm": "b_height_cm_phys",
            "reach_cm": "b_reach_cm_phys",
            "age": "b_age_phys",
        }
    )[["fighter_b", "b_height_cm_phys", "b_reach_cm_phys", "b_age_phys"]]
    base = base.merge(fa, on="fighter_a", how="left").merge(fb, on="fighter_b", how="left")

    base["a_height_cm"] = base["a_height_cm_phys"].fillna(175)
    base["b_height_cm"] = base["b_height_cm_phys"].fillna(175)
    base["a_reach_cm"] = base["a_reach_cm_phys"].fillna(180)
    base["b_reach_cm"] = base["b_reach_cm_phys"].fillna(180)
    base["a_age_years"] = base["a_age"].fillna(base["a_age_phys"]).fillna(30)
    base["b_age_years"] = base["b_age"].fillna(base["b_age_phys"]).fillna(30)

    base["diff_age_years"] = base["a_age_years"] - base["b_age_years"]
    base["diff_height_cm"] = base["a_height_cm"] - base["b_height_cm"]
    base["diff_reach_cm"] = base["a_reach_cm"] - base["b_reach_cm"]
    base["diff_wins"] = base["a_wins"] - base["b_wins"]
    base["diff_losses"] = base["a_losses"] - base["b_losses"]
    base["diff_total_fights"] = base["a_total_fights"] - base["b_total_fights"]
    base["diff_win_streak"] = base["a_win_streak"] - base["b_win_streak"]
    base["diff_win_rate_career"] = base["a_win_rate_career"] - base["b_win_rate_career"]
    base["diff_win_rate_last5"] = base["a_win_rate_last5"] - base["b_win_rate_last5"]
    base["diff_sig_str_land_per_min"] = base["a_sig_str_land_per_min"] - base["b_sig_str_land_per_min"]
    base["diff_sig_str_acc"] = base["a_sig_str_acc"] - base["b_sig_str_acc"]
    base["diff_sig_str_absorbed_per_min"] = (
        base["a_sig_str_absorbed_per_min"] - base["b_sig_str_absorbed_per_min"]
    )
    base["diff_knockdowns_per_min"] = base["a_knockdowns_per_min"] - base["b_knockdowns_per_min"]
    base["diff_striker_score"] = base["a_striker_score"] - base["b_striker_score"]
    base["diff_td_avg"] = base["a_td_avg"] - base["b_td_avg"]
    base["diff_td_acc"] = base["a_td_acc"] - base["b_td_acc"]
    base["diff_td_def"] = base["a_td_def"] - base["b_td_def"]
    base["diff_sub_att_per15"] = base["a_sub_att_per15"] - base["b_sub_att_per15"]
    base["diff_grappler_score"] = base["a_grappler_score"] - base["b_grappler_score"]
    base["diff_ko_win_rate"] = base["a_ko_win_rate"] - base["b_ko_win_rate"]
    base["diff_sub_win_rate"] = base["a_sub_win_rate"] - base["b_sub_win_rate"]
    base["diff_elo"] = base["elo_a"] - base["elo_b"]
    base["diff_layoff_days"] = base["a_layoff_days"] - base["b_layoff_days"]
    base["diff_control_time_per_min"] = (
        base["a_control_time_per_min"] - base["b_control_time_per_min"]
    )

    base["is_title"] = base["is_title"].astype(int)
    base["is_5_rounds"] = base["is_5_rounds"].astype(int)
    base["y"] = base["winner_a"].astype(int)
    base["fight_year"] = base["fight_date"].dt.year

    # Target encoding for weight class (fit on past only during training; here store raw)
    base["weight_class_te"] = 0.0

    feature_cols = diff_cols + context_cols
    out = base[
        [
            "fight_id",
            "fight_date",
            "fight_year",
            "fighter_a",
            "fighter_b",
            "weight_class",
            "y",
            "elo_a",
            "elo_b",
        ]
        + feature_cols
    ].copy()
    # elo_a/b kept for Elo baseline metrics in training

    for c in diff_cols:
        out[c] = out[c].fillna(0.0)

    if processed_dir:
        processed_dir = Path(processed_dir)
        processed_dir.mkdir(parents=True, exist_ok=True)
        out.to_parquet(processed_dir / "fight_features.parquet", index=False)
        models_dir = project_root() / load_config()["paths"]["models_dir"]
        models_dir.mkdir(parents=True, exist_ok=True)
        with (models_dir / "feature_config.json").open("w", encoding="utf-8") as f:
            json.dump({"feature_columns": feature_cols, "diff_columns": diff_cols}, f, indent=2)

    return out
