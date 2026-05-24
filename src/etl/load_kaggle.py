from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from src.config import load_config, project_root
from src.etl.clean import clean_fight_stats, clean_fights, clean_fighters

SKIP_CSV_NAMES = frozenset({"preprocessed_data.csv"})
SAMPLE_NAME_HINTS = ("ufc_sample",)
TOTAL_NAME_HINTS = ("raw_total_fight_data", "fight_totals")
MASTER_NAME_HINTS = ("data", "ufc-master", "ufc_master", "ufcstats_master")


def _normalize_col(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _read_csv_file(path: Path) -> pd.DataFrame:
    for sep in (",", ";", "\t"):
        df = pd.read_csv(path, sep=sep, low_memory=False)
        if df.shape[1] > 1:
            df.columns = [_normalize_col(c) for c in df.columns]
            return df
    raise ValueError(f"Could not parse {path} as a multi-column CSV")


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    cols = set(df.columns)
    for c in candidates:
        if c in cols:
            return c
    return None


def _is_master_fight_table(df: pd.DataFrame) -> bool:
    return all(
        _pick_col(df, group) is not None
        for group in (
            ["r_fighter", "red_fighter", "fighter_a"],
            ["b_fighter", "blue_fighter", "fighter_b"],
            ["date", "fight_date", "event_date"],
        )
    )


def _is_fight_totals_table(df: pd.DataFrame) -> bool:
    if not _is_master_fight_table(df):
        return False
    return _pick_col(df, ["r_sig_str", "r_sig_str_land", "r_kd", "r_td"]) is not None


def _name_has_hint(name: str, hints: tuple[str, ...]) -> bool:
    stem = Path(name).stem.lower()
    return any(hint in stem for hint in hints)


def _is_sample_name(name: str) -> bool:
    return _name_has_hint(name, SAMPLE_NAME_HINTS)


def _is_totals_name(name: str) -> bool:
    return _name_has_hint(name, TOTAL_NAME_HINTS)


def _load_csv_frames(raw_dir: Path) -> list[tuple[str, pd.DataFrame]]:
    frames: list[tuple[str, pd.DataFrame]] = []
    for path in sorted(raw_dir.glob("*.csv")):
        if path.name in SKIP_CSV_NAMES:
            continue
        frames.append((path.name, _read_csv_file(path)))
    if not frames:
        raise FileNotFoundError(
            f"No usable CSV in {raw_dir}. Add data.csv (rajeevw/ufcdata) or run generate_sample_data.py"
        )
    return frames


def _extract_side_stats(raw: pd.DataFrame, side: str) -> pd.DataFrame:
    prefix = "r" if side == "a" else "b"
    p = f"{prefix}_"
    stat_map = {
        "sig_str_land": [f"{p}sig_str", f"{p}sig_str_land"],
        "sig_str_att": [f"{p}sig_str_att", f"{p}total_str_att"],
        "td_land": [f"{p}td", f"{p}td_land"],
        "td_att": [f"{p}td_att"],
        "sub_att": [f"{p}sub_att"],
        "ctrl_sec": [f"{p}ctrl", f"{p}ctrl_time_sec"],
        "kd": [f"{p}kd"],
    }
    out: dict[str, pd.Series] = {}
    for key, candidates in stat_map.items():
        col = _pick_col(raw, candidates)
        out[key] = pd.to_numeric(raw[col], errors="coerce") if col else pd.NA
    return pd.DataFrame({f"{side}_{k}": v for k, v in out.items()})


def _enrich_from_totals(raw: pd.DataFrame) -> pd.DataFrame:
    fighter_a_col = _pick_col(raw, ["r_fighter", "fighter_a"]) or "r_fighter"
    fighter_b_col = _pick_col(raw, ["b_fighter", "fighter_b"]) or "b_fighter"
    date_col = _pick_col(raw, ["date", "fight_date"]) or "date"
    keys = pd.DataFrame(
        {
            "fighter_a": raw[fighter_a_col].astype(str).str.strip(),
            "fighter_b": raw[fighter_b_col].astype(str).str.strip(),
            "fight_date": pd.to_datetime(raw[date_col], errors="coerce"),
        }
    )
    stats = pd.concat([_extract_side_stats(raw, "a"), _extract_side_stats(raw, "b")], axis=1)
    enrich = pd.concat([keys, stats], axis=1)
    return _dedupe_frame(enrich, key_cols=["fighter_a", "fighter_b", "fight_date"])


def _merge_fight_totals(rows: pd.DataFrame, totals_enrich: pd.DataFrame) -> pd.DataFrame:
    if totals_enrich.empty:
        return rows
    stat_cols = [c for c in totals_enrich.columns if c not in {"fighter_a", "fighter_b", "fight_date"}]
    merged = rows.merge(
        totals_enrich,
        on=["fighter_a", "fighter_b", "fight_date"],
        how="left",
        suffixes=("", "__totals"),
    )
    for col in stat_cols:
        totals_col = f"{col}__totals"
        if totals_col not in merged.columns:
            continue
        if col in merged.columns:
            merged[col] = merged[totals_col].combine_first(merged[col])
        else:
            merged[col] = merged[totals_col]
        merged = merged.drop(columns=[totals_col])
    return merged


def _dedupe_frame(df: pd.DataFrame, *, key_cols: list[str]) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out["_score"] = out.notna().sum(axis=1)
    for col in key_cols:
        if col == "fight_date":
            out["_key_fight_date"] = pd.to_datetime(out[col], errors="coerce").dt.strftime("%Y-%m-%d")
        else:
            out[f"_key_{col}"] = out[col].astype(str).str.strip().str.lower()
    dedupe_cols = [c for c in out.columns if c.startswith("_key_")]
    out = out.sort_values("_score", ascending=False).drop_duplicates(dedupe_cols, keep="first")
    out = out.drop(columns=["_score", *dedupe_cols])
    return out.reset_index(drop=True)


def _to_fight_rows(raw: pd.DataFrame) -> pd.DataFrame:
    """Map wide Red/Blue UFC CSV rows to long fight table."""
    fighter_a_col = _pick_col(raw, ["r_fighter", "red_fighter", "fighter_a", "red"])
    fighter_b_col = _pick_col(raw, ["b_fighter", "blue_fighter", "fighter_b", "blue"])
    date_col = _pick_col(raw, ["date", "fight_date", "event_date"])
    winner_col = _pick_col(raw, ["winner", "winning_fighter"])
    weight_col = _pick_col(raw, ["weight_class", "weightclass", "weight", "fight_type"])
    title_col = _pick_col(raw, ["title_bout", "title_fight", "is_title"])
    rounds_col = _pick_col(raw, ["number_of_rounds", "rounds", "num_rounds", "format"])
    method_col = _pick_col(raw, ["finish", "method", "win_type", "win_by"])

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
        wl = w.str.lower()
        rows["winner_a"] = pd.NA
        rows.loc[wl.isin(["red", "r"]), "winner_a"] = 1.0
        rows.loc[wl.isin(["blue", "b"]), "winner_a"] = 0.0
        rows.loc[w == rows["fighter_a"], "winner_a"] = 1.0
        rows.loc[w == rows["fighter_b"], "winner_a"] = 0.0
        rows.loc[wl.isin(["draw", "nc", "no contest", "nan", "none", ""]), "winner_a"] = pd.NA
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

    stat_map = {
        "sig_str_land": ["r_sig_str_land", "r_sig_str", "r_avg_sig_str_landed"],
        "sig_str_att": ["r_sig_str_att", "r_avg_sig_str_att"],
        "sig_str_absorbed": ["r_sig_str_absorbed", "r_avg_opp_sig_str_landed"],
        "td_land": ["r_td_land", "r_td", "r_avg_td_landed"],
        "td_att": ["r_td_att", "r_avg_td_att"],
        "sub_att": ["r_sub_att", "r_avg_sub_att"],
        "ctrl_sec": ["r_ctrl_time_sec", "r_ctrl", "r_avg_ctrl_time_sec"],
        "kd": ["r_kd", "r_avg_kd"],
        "age": ["r_age", "red_age"],
        "height_cm": ["r_height_cm", "r_height_cms", "r_height"],
        "reach_cm": ["r_reach_cm", "r_reach_cms", "r_reach"],
    }
    stat_map_b = {
        "sig_str_land": ["b_sig_str_land", "b_sig_str", "b_avg_sig_str_landed"],
        "sig_str_att": ["b_sig_str_att", "b_avg_sig_str_att"],
        "sig_str_absorbed": ["b_sig_str_absorbed", "b_avg_opp_sig_str_landed"],
        "td_land": ["b_td_land", "b_td", "b_avg_td_landed"],
        "td_att": ["b_td_att", "b_avg_td_att"],
        "sub_att": ["b_sub_att", "b_avg_sub_att"],
        "ctrl_sec": ["b_ctrl_time_sec", "b_ctrl", "b_avg_ctrl_time_sec"],
        "kd": ["b_kd", "b_avg_kd"],
        "age": ["b_age", "blue_age"],
        "height_cm": ["b_height_cm", "b_height_cms", "b_height"],
        "reach_cm": ["b_reach_cm", "b_reach_cms", "b_reach"],
    }

    for side, smap in ("a", stat_map), ("b", stat_map_b):
        for key, candidates in smap.items():
            col = _pick_col(raw, candidates)
            rows[f"{side}_{key}"] = pd.to_numeric(raw[col], errors="coerce") if col else pd.NA

    mins_col = _pick_col(raw, ["fight_time_min", "total_time_fought", "time_fought"])
    if mins_col:
        mins = pd.to_numeric(raw[mins_col], errors="coerce")
    else:
        secs_col = _pick_col(raw, ["fight_time_sec", "total_time", "last_round_time"])
        mins = (
            pd.to_numeric(raw[secs_col], errors="coerce") / 60.0
            if secs_col
            else pd.Series(float("nan"), index=raw.index)
        )
    rows["fight_minutes"] = mins.fillna(rows["num_rounds"] * 5.0)

    return rows


def load_raw_csvs(raw_dir: Path | None = None) -> pd.DataFrame:
    raw_dir = raw_dir or project_root() / load_config()["paths"]["raw_dir"]
    frames = _load_csv_frames(Path(raw_dir))

    has_real_master = any(
        _is_master_fight_table(df) and not _is_sample_name(name) and not _is_totals_name(name)
        for name, df in frames
    )

    master_frames: list[pd.DataFrame] = []
    totals_frames: list[pd.DataFrame] = []

    for name, df in frames:
        if _is_sample_name(name) and has_real_master:
            continue
        if _is_totals_name(name) and _is_fight_totals_table(df):
            totals_frames.append(df)
            continue
        if _is_master_fight_table(df):
            master_frames.append(df)

    if not master_frames:
        raise ValueError("No master fight CSV (need R_fighter, B_fighter, date).")

    rows = pd.concat([_to_fight_rows(df) for df in master_frames], ignore_index=True)
    rows = _dedupe_frame(rows, key_cols=["fighter_a", "fighter_b", "fight_date"])

    if totals_frames:
        enrich = pd.concat([_enrich_from_totals(df) for df in totals_frames], ignore_index=True)
        enrich = _dedupe_frame(enrich, key_cols=["fighter_a", "fighter_b", "fight_date"])
        rows = _merge_fight_totals(rows, enrich)
        rows = _dedupe_frame(rows, key_cols=["fighter_a", "fighter_b", "fight_date"])
    return rows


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
