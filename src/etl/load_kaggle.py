from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from src.config import load_config, project_root
from src.etl.clean import clean_fight_stats, clean_fights, clean_fighters


def _normalize_col(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _read_csvs(raw_dir: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in sorted(raw_dir.glob("*.csv")):
        df = pd.read_csv(path, low_memory=False)
        df.columns = [_normalize_col(c) for c in df.columns]
        df["__source_file"] = path.name
        frames.append(df)
    if not frames:
        raise FileNotFoundError(
            f"No CSV files in {raw_dir}. Add Kaggle data or run: python scripts/generate_sample_data.py"
        )
    return pd.concat(frames, ignore_index=True)


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    cols = set(df.columns)
    for c in candidates:
        if c in cols:
            return c
    return None


def _to_fight_rows(raw: pd.DataFrame) -> pd.DataFrame:
    """Map wide Red/Blue UFC CSV rows to long fight table."""
    fighter_a_col = _pick_col(raw, ["r_fighter", "red_fighter", "fighter_a", "red"])
    fighter_b_col = _pick_col(raw, ["b_fighter", "blue_fighter", "fighter_b", "blue"])
    date_col = _pick_col(raw, ["date", "fight_date", "event_date"])
    winner_col = _pick_col(raw, ["winner", "winning_fighter"])
    weight_col = _pick_col(raw, ["weight_class", "weightclass", "weight"])
    title_col = _pick_col(raw, ["title_bout", "title_fight", "is_title"])
    rounds_col = _pick_col(raw, ["number_of_rounds", "rounds", "num_rounds"])
    method_col = _pick_col(raw, ["finish", "method", "win_type"])

    if not all([fighter_a_col, fighter_b_col, date_col]):
        raise ValueError(
            "Could not detect fighter/date columns. Expected R_fighter/B_fighter/Date style CSV."
        )

    rows = pd.DataFrame(
        {
            "fighter_a": raw[fighter_a_col].astype(str).str.strip(),
            "fighter_b": raw[fighter_b_col].astype(str).str.strip(),
            "fight_date": pd.to_datetime(raw[date_col], errors="coerce"),
            "weight_class": raw[weight_col] if weight_col else "Unknown",
            "method": raw[method_col] if method_col else None,
        }
    )

    if winner_col:
        w = raw[winner_col].astype(str).str.strip()
        rows["winner_a"] = (w == rows["fighter_a"]).astype(float)
        rows.loc[w.str.lower().isin(["draw", "nc", "no contest", "nan"]), "winner_a"] = pd.NA
        rows.loc[~(w.isin(rows["fighter_a"]) | w.isin(rows["fighter_b"])), "winner_a"] = pd.NA
    else:
        rows["winner_a"] = pd.NA

    if title_col:
        rows["is_title"] = raw[title_col].astype(str).str.lower().isin(
            ["true", "1", "yes", "title bout"]
        )
    else:
        rows["is_title"] = False

    if rounds_col:
        rows["num_rounds"] = pd.to_numeric(raw[rounds_col], errors="coerce").fillna(3).astype(int)
    else:
        rows["num_rounds"] = 3

    rows["fight_id"] = (
        rows["fight_date"].dt.strftime("%Y%m%d")
        + "_"
        + rows["fighter_a"].str.replace(" ", "_")
        + "_vs_"
        + rows["fighter_b"].str.replace(" ", "_")
    )

    # Per-fight stats from R_* / B_* columns
    stat_map = {
        "sig_str_land": ["r_sig_str_land", "red_sig_str_land"],
        "sig_str_att": ["r_sig_str_att", "red_sig_str_att"],
        "sig_str_absorbed": ["r_sig_str_absorbed", "red_sig_str_absorbed"],
        "td_land": ["r_td_land", "red_td_land"],
        "td_att": ["r_td_att", "red_td_att"],
        "sub_att": ["r_sub_att", "red_sub_att"],
        "ctrl_sec": ["r_ctrl_time_sec", "red_ctrl", "r_ctrl"],
        "kd": ["r_kd", "red_kd"],
        "age": ["r_age", "red_age"],
        "height_cm": ["r_height_cm", "red_height_cm", "r_height"],
        "reach_cm": ["r_reach_cm", "red_reach_cm", "r_reach"],
    }
    stat_map_b = {
        "sig_str_land": ["b_sig_str_land", "blue_sig_str_land"],
        "sig_str_att": ["b_sig_str_att", "blue_sig_str_att"],
        "sig_str_absorbed": ["b_sig_str_absorbed", "blue_sig_str_absorbed"],
        "td_land": ["b_td_land", "blue_td_land"],
        "td_att": ["b_td_att", "blue_td_att"],
        "sub_att": ["b_sub_att", "blue_sub_att"],
        "ctrl_sec": ["b_ctrl_time_sec", "blue_ctrl", "b_ctrl"],
        "kd": ["b_kd", "blue_kd"],
        "age": ["b_age", "blue_age"],
        "height_cm": ["b_height_cm", "blue_height_cm", "b_height"],
        "reach_cm": ["b_reach_cm", "blue_reach_cm", "b_reach"],
    }

    stats_a = {}
    stats_b = {}
    for key, candidates in stat_map.items():
        col = _pick_col(raw, candidates)
        stats_a[key] = pd.to_numeric(raw[col], errors="coerce") if col else pd.NA
    for key, candidates in stat_map_b.items():
        col = _pick_col(raw, candidates)
        stats_b[key] = pd.to_numeric(raw[col], errors="coerce") if col else pd.NA

    for key in stat_map:
        rows[f"a_{key}"] = stats_a.get(key, pd.NA)
        rows[f"b_{key}"] = stats_b.get(key, pd.NA)

    # Fight duration in seconds for per-minute rates
    mins_col = _pick_col(raw, ["fight_time_min", "total_time_fought", "time_fought"])
    if mins_col:
        mins = pd.to_numeric(raw[mins_col], errors="coerce")
    else:
        secs_col = _pick_col(raw, ["fight_time_sec", "total_time"])
        mins = pd.to_numeric(raw[secs_col], errors="coerce") / 60.0 if secs_col else pd.NA
    rows["fight_minutes"] = mins.fillna(rows["num_rounds"] * 5.0)

    return rows


def load_raw_csvs(raw_dir: Path | None = None) -> pd.DataFrame:
    cfg = load_config()
    raw_dir = raw_dir or project_root() / cfg["paths"]["raw_dir"]
    raw = _read_csvs(Path(raw_dir))
    return _to_fight_rows(raw)


def run_etl(raw_dir: Path | None = None, processed_dir: Path | None = None) -> dict[str, Path]:
    cfg = load_config()
    processed_dir = processed_dir or project_root() / cfg["paths"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    fights_raw = load_raw_csvs(raw_dir)
    fights = clean_fights(fights_raw, min_year=cfg["project"]["min_fight_year"])
    fighters = clean_fighters(fights)
    fight_stats = clean_fight_stats(fights)

    paths = {
        "fights": processed_dir / "fights.parquet",
        "fighters": processed_dir / "fighters.parquet",
        "fight_stats": processed_dir / "fight_stats.parquet",
    }
    fights.to_parquet(paths["fights"], index=False)
    fighters.to_parquet(paths["fighters"], index=False)
    fight_stats.to_parquet(paths["fight_stats"], index=False)
    return paths
