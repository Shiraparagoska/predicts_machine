from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import load_config


def _safe_div(num: float, den: float, default: float = 0.0) -> float:
    if den is None or den == 0 or (isinstance(den, float) and np.isnan(den)):
        return default
    return float(num) / float(den)


def _method_flags(method: str | None) -> tuple[bool, bool]:
    if method is None or (isinstance(method, float) and np.isnan(method)):
        return False, False
    m = str(method).lower()
    is_ko = any(x in m for x in ("ko", "tko", "knock"))
    is_sub = "sub" in m
    return is_ko, is_sub


def enrich_fight_stats(fight_stats: pd.DataFrame, fights: pd.DataFrame) -> pd.DataFrame:
    """Per-fight derived rates for each fighter appearance."""
    fs = fight_stats.merge(
        fights[["fight_id", "method", "weight_class"]],
        on="fight_id",
        how="left",
    )
    mins = fs["fight_minutes"].replace(0, np.nan).fillna(5.0)
    fs["sig_str_land_per_min"] = fs.get("sig_str_land", 0).fillna(0) / mins
    fs["sig_str_absorbed_per_min"] = fs.get("sig_str_absorbed", 0).fillna(0) / mins
    fs["sig_str_acc"] = fs.apply(
        lambda r: _safe_div(r.get("sig_str_land", 0), r.get("sig_str_att", 0)), axis=1
    )
    fs["td_avg"] = fs.get("td_land", 0).fillna(0) / mins * 15.0
    fs["td_acc"] = fs.apply(lambda r: _safe_div(r.get("td_land", 0), r.get("td_att", 0)), axis=1)
    fs["sub_att_per15"] = fs.get("sub_att", 0).fillna(0) / mins * 15.0
    fs["control_time_per_min"] = fs.get("ctrl_sec", 0).fillna(0) / 60.0 / mins
    fs["knockdowns_per_min"] = fs.get("kd", 0).fillna(0) / mins

    ko_sub = fs["method"].map(lambda m: _method_flags(m))
    fs["win_by_ko"] = fs["won"] & ko_sub.map(lambda x: x[0])
    fs["win_by_sub"] = fs["won"] & ko_sub.map(lambda x: x[1])

    # Opponent TD defense proxy: when this fighter is on defense, use opponent td success
    return fs.sort_values(["fighter_name", "fight_date"])


def _aggregate_history(prior: pd.DataFrame) -> dict[str, float]:
    if prior.empty:
        return {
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
            "ko_wins": 0,
            "sub_wins": 0,
            "ko_win_rate": 0.0,
            "sub_win_rate": 0.0,
            "layoff_days": 365.0,
        }

    wins = int(prior["won"].sum())
    losses = len(prior) - wins
    streak = 0
    for w in prior.sort_values("fight_date", ascending=False)["won"]:
        if w:
            streak += 1
        else:
            break

    last5 = prior.sort_values("fight_date", ascending=False).head(5)
    ko_wins = int(prior.loc[prior["won"], "win_by_ko"].sum()) if wins else 0
    sub_wins = int(prior.loc[prior["won"], "win_by_sub"].sum()) if wins else 0

    last_date = prior["fight_date"].max()
    layoff = 365.0  # overwritten by caller with current fight date

    return {
        "wins": wins,
        "losses": losses,
        "total_fights": len(prior),
        "win_streak": streak,
        "win_rate_career": wins / len(prior),
        "win_rate_last5": last5["won"].mean() if len(last5) else 0.0,
        "sig_str_land_per_min": prior["sig_str_land_per_min"].mean(),
        "sig_str_acc": prior["sig_str_acc"].mean(),
        "sig_str_absorbed_per_min": prior["sig_str_absorbed_per_min"].mean(),
        "knockdowns_per_min": prior["knockdowns_per_min"].mean(),
        "td_avg": prior["td_avg"].mean(),
        "td_acc": prior["td_acc"].mean(),
        "td_def": 1.0 - prior["td_acc"].mean(),  # proxy
        "sub_att_per15": prior["sub_att_per15"].mean(),
        "control_time_per_min": prior["control_time_per_min"].mean(),
        "ko_wins": ko_wins,
        "sub_wins": sub_wins,
        "ko_win_rate": ko_wins / max(wins, 1),
        "sub_win_rate": sub_wins / max(wins, 1),
        "layoff_days": layoff,
        "_last_fight_date": last_date,
    }


def striker_score(row: dict) -> float:
    return (
        row["sig_str_land_per_min"]
        + 5.0 * row["sig_str_acc"]
        + 3.0 * row["ko_win_rate"]
    )


def grappler_score(row: dict) -> float:
    return (
        row["td_avg"]
        + 3.0 * row["td_acc"]
        + row["sub_att_per15"]
        + 3.0 * row["sub_win_rate"]
    )


def build_fighter_snapshots(
    fight_stats: pd.DataFrame, fights: pd.DataFrame
) -> pd.DataFrame:
    """One row per fighter per fight with point-in-time career stats (pre-fight)."""
    fs = enrich_fight_stats(fight_stats, fights)

    snapshots: list[dict] = []
    for fighter, group in fs.groupby("fighter_name"):
        group = group.sort_values("fight_date")
        history: list[pd.Series] = []
        for _, row in group.iterrows():
            prior = pd.DataFrame(history)
            agg = _aggregate_history(prior)
            if prior.shape[0]:
                agg["layoff_days"] = (row["fight_date"] - agg.pop("_last_fight_date")).days
            else:
                agg.pop("_last_fight_date", None)
                agg["layoff_days"] = 365.0

            agg["fighter_name"] = fighter
            agg["fight_id"] = row["fight_id"]
            agg["fight_date"] = row["fight_date"]
            agg["corner"] = row["corner"]
            agg["age"] = row.get("age", np.nan)
            agg["striker_score"] = striker_score(agg)
            agg["grappler_score"] = grappler_score(agg)
            snapshots.append(agg)
            history.append(row)

    return pd.DataFrame(snapshots)
