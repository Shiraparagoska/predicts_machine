from __future__ import annotations

import pandas as pd

from src.config import load_config
from src.features.elo import compute_elo_history, elo_win_prob
from src.features.rolling import build_fighter_snapshots, grappler_score, striker_score


def _latest_snapshot(snaps: pd.DataFrame, fighter: str, as_of: pd.Timestamp) -> dict:
    sub = snaps[(snaps["fighter_name"] == fighter) & (snaps["fight_date"] < as_of)]
    if sub.empty:
        base = {
            "wins": 0,
            "losses": 0,
            "total_fights": 0,
            "win_streak": 0,
            "win_rate_career": 0.0,
            "win_rate_last5": 0.0,
            "sig_str_land_per_min": 0.0,
            "sig_str_acc": 0.0,
            "sig_str_absorbed_per_min": 0.0,
            "knockdowns_per_min": 0.0,
            "td_avg": 0.0,
            "td_acc": 0.0,
            "td_def": 0.0,
            "sub_att_per15": 0.0,
            "control_time_per_min": 0.0,
            "ko_win_rate": 0.0,
            "sub_win_rate": 0.0,
            "layoff_days": 365.0,
            "age": 30.0,
        }
        base["striker_score"] = striker_score(base)
        base["grappler_score"] = grappler_score(base)
        return base
    row = sub.sort_values("fight_date").iloc[-1].to_dict()
    return row


def build_matchup_row(
    fights: pd.DataFrame,
    fight_stats: pd.DataFrame,
    fighters: pd.DataFrame,
    fighter_a: str,
    fighter_b: str,
    weight_class: str,
    is_title: bool,
    num_rounds: int,
    as_of: pd.Timestamp,
    weight_class_te: float,
) -> pd.DataFrame:
    cfg = load_config()
    diff_cols = cfg["features"]["diff_columns"]
    context_cols = cfg["features"]["context_columns"]

    hist = fights[fights["fight_date"] < as_of].copy()
    hist_elo = compute_elo_history(hist)
    elo_a, elo_b = 1500.0, 1500.0
    for _, r in hist_elo.iterrows():
        if r["fighter_a"] == fighter_a:
            elo_a = r["elo_a"]
        if r["fighter_b"] == fighter_a:
            elo_a = r["elo_b"]
        if r["fighter_a"] == fighter_b:
            elo_b = r["elo_a"]
        if r["fighter_b"] == fighter_b:
            elo_b = r["elo_b"]

    fs_hist = fight_stats[fight_stats["fight_date"] < as_of]
    snaps = build_fighter_snapshots(fs_hist, hist)

    sa = _latest_snapshot(snaps, fighter_a, as_of)
    sb = _latest_snapshot(snaps, fighter_b, as_of)

    phys_a = fighters[fighters["name"] == fighter_a]
    phys_b = fighters[fighters["name"] == fighter_b]
    height_a = float(phys_a["height_cm"].iloc[-1]) if len(phys_a) else 175.0
    height_b = float(phys_b["height_cm"].iloc[-1]) if len(phys_b) else 175.0
    reach_a = float(phys_a["reach_cm"].iloc[-1]) if len(phys_a) else 180.0
    reach_b = float(phys_b["reach_cm"].iloc[-1]) if len(phys_b) else 180.0
    def _fighter_age(snap: dict, phys: pd.DataFrame) -> float:
        v = snap.get("age")
        if v is not None and not (isinstance(v, float) and pd.isna(v)):
            return float(v)
        if len(phys):
            return float(phys["age"].iloc[-1])
        return 30.0

    age_a = _fighter_age(sa, phys_a)
    age_b = _fighter_age(sb, phys_b)

    row: dict = {
        "fighter_a": fighter_a,
        "fighter_b": fighter_b,
        "weight_class": weight_class,
        "fight_date": as_of,
        "elo_a": elo_a,
        "elo_b": elo_b,
        "diff_age_years": age_a - age_b,
        "diff_height_cm": height_a - height_b,
        "diff_reach_cm": reach_a - reach_b,
        "diff_wins": sa["wins"] - sb["wins"],
        "diff_losses": sa["losses"] - sb["losses"],
        "diff_total_fights": sa["total_fights"] - sb["total_fights"],
        "diff_win_streak": sa["win_streak"] - sb["win_streak"],
        "diff_win_rate_career": sa["win_rate_career"] - sb["win_rate_career"],
        "diff_win_rate_last5": sa["win_rate_last5"] - sb["win_rate_last5"],
        "diff_sig_str_land_per_min": sa["sig_str_land_per_min"] - sb["sig_str_land_per_min"],
        "diff_sig_str_acc": sa["sig_str_acc"] - sb["sig_str_acc"],
        "diff_sig_str_absorbed_per_min": sa["sig_str_absorbed_per_min"] - sb["sig_str_absorbed_per_min"],
        "diff_knockdowns_per_min": sa["knockdowns_per_min"] - sb["knockdowns_per_min"],
        "diff_striker_score": sa["striker_score"] - sb["striker_score"],
        "diff_td_avg": sa["td_avg"] - sb["td_avg"],
        "diff_td_acc": sa["td_acc"] - sb["td_acc"],
        "diff_td_def": sa["td_def"] - sb["td_def"],
        "diff_sub_att_per15": sa["sub_att_per15"] - sb["sub_att_per15"],
        "diff_grappler_score": sa["grappler_score"] - sb["grappler_score"],
        "diff_ko_win_rate": sa["ko_win_rate"] - sb["ko_win_rate"],
        "diff_sub_win_rate": sa["sub_win_rate"] - sb["sub_win_rate"],
        "diff_elo": elo_a - elo_b,
        "diff_layoff_days": sa["layoff_days"] - sb["layoff_days"],
        "diff_control_time_per_min": sa["control_time_per_min"] - sb["control_time_per_min"],
        "is_title": int(is_title),
        "is_5_rounds": int(num_rounds >= 5),
        "weight_class_te": weight_class_te,
    }

    out = pd.DataFrame([row])
    out["elo_a"] = elo_a
    out["elo_b"] = elo_b
    feature_cols = diff_cols + context_cols
    return out[feature_cols], out
