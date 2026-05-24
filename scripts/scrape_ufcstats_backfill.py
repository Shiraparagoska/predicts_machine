"""Backfill completed UFC fights from UFCStats into raw CSV files."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, project_root
from src.scrape.ufcstats_client import UFCStatsClient, UFCStatsClientConfig
from src.scrape.ufcstats_parse import (
    EventMeta,
    parse_event_page,
    parse_events_index,
    parse_fight_page,
    parse_fighter_profile,
)

EVENT_INDEX_URL = "http://www.ufcstats.com/statistics/events/completed?page=all"
MASTER_FILENAME = "ufcstats_master_2021_2026.csv"
TOTALS_FILENAME = "ufcstats_fight_totals_2021_2026.csv"


def _dedupe_export(df: pd.DataFrame, date_col: str, a_col: str, b_col: str) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out["_score"] = out.notna().sum(axis=1)
    out["_key_date"] = pd.to_datetime(out[date_col], errors="coerce").dt.strftime("%Y-%m-%d")
    out["_key_a"] = out[a_col].astype(str).str.strip().str.lower()
    out["_key_b"] = out[b_col].astype(str).str.strip().str.lower()
    out = out.sort_values("_score", ascending=False).drop_duplicates(
        ["_key_date", "_key_a", "_key_b"], keep="first"
    )
    return out.drop(columns=["_score", "_key_date", "_key_a", "_key_b"]).reset_index(drop=True)


def _merge_existing(path: Path, fresh: pd.DataFrame, *, date_col: str, a_col: str, b_col: str) -> pd.DataFrame:
    if path.exists():
        existing = pd.read_csv(path, low_memory=False)
        fresh = pd.concat([existing, fresh], ignore_index=True)
    return _dedupe_export(fresh, date_col=date_col, a_col=a_col, b_col=b_col)


def run_backfill(
    *,
    start_year: int = 2021,
    end_year: int = 2026,
    since_date: str | None = None,
    max_date: str | None = None,
    overwrite: bool = False,
    skip_fighter_profiles: bool = False,
    headless: bool = True,
    limit_events: int | None = None,
) -> dict[str, Path]:
    cfg = load_config()
    raw_dir = project_root() / cfg["paths"]["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    master_path = raw_dir / MASTER_FILENAME
    totals_path = raw_dir / TOTALS_FILENAME
    since_ts = pd.Timestamp(since_date) if since_date else None
    max_ts = pd.Timestamp(max_date) if max_date else pd.Timestamp.today().normalize()

    master_rows: list[dict[str, object]] = []
    totals_rows: list[dict[str, object]] = []

    with UFCStatsClient(UFCStatsClientConfig(headless=headless)) as client:
        events_html = client.fetch_html(
            EVENT_INDEX_URL, "tr.b-statistics__table-row a[href*='event-details/']"
        )
        events = parse_events_index(
            events_html,
            start_year=start_year,
            end_year=end_year,
            since_date=since_ts,
            max_date=max_ts,
        )
        if limit_events is not None:
            events = events[:limit_events]

        print(f"Found {len(events)} completed events to scrape.")
        fighter_cache: dict[str, dict[str, float | None]] = {}

        def get_profile(profile_url: str, as_of_date: pd.Timestamp) -> dict[str, float | None]:
            if skip_fighter_profiles or not profile_url:
                return {}
            cached = fighter_cache.get(profile_url)
            if cached is not None:
                return cached
            html = client.fetch_html(profile_url, "span.b-content__title-highlight")
            parsed = parse_fighter_profile(html, as_of_date=as_of_date)
            fighter_cache[profile_url] = parsed
            return parsed

        for idx, event in enumerate(events, start=1):
            print(f"[{idx}/{len(events)}] {event.date.date()} {event.name}")
            event_html = client.fetch_html(event.event_url, "a[href*='fight-details/']")
            fight_urls = parse_event_page(event_html)
            for fight_idx, fight_url in enumerate(fight_urls, start=1):
                try:
                    fight_html = client.fetch_html(fight_url, "table.b-fight-details__table")
                    master_row, totals_row = parse_fight_page(
                        fight_html,
                        event=event,
                        fight_url=fight_url,
                        get_profile=get_profile,
                    )
                    master_rows.append(master_row)
                    totals_rows.append(totals_row)
                except Exception as err:  # pragma: no cover - live scrape variability
                    print(f"  ! failed fight {fight_idx}/{len(fight_urls)}: {fight_url} ({err})")
            print(f"    collected fights so far: {len(master_rows)}")

    if not master_rows:
        raise RuntimeError("Scraper produced no fights.")

    master_df = _dedupe_export(pd.DataFrame(master_rows), date_col="Date", a_col="R_fighter", b_col="B_fighter")
    totals_df = _dedupe_export(pd.DataFrame(totals_rows), date_col="date", a_col="R_fighter", b_col="B_fighter")

    if not overwrite:
        master_df = _merge_existing(master_path, master_df, date_col="Date", a_col="R_fighter", b_col="B_fighter")
        totals_df = _merge_existing(totals_path, totals_df, date_col="date", a_col="R_fighter", b_col="B_fighter")

    master_df.to_csv(master_path, index=False)
    totals_df.to_csv(totals_path, index=False)
    print(f"Wrote {len(master_df)} rows to {master_path}")
    print(f"Wrote {len(totals_df)} rows to {totals_path}")
    return {"master": master_path, "totals": totals_path}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=2021)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--since-date", type=str, default=None)
    parser.add_argument("--max-date", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-fighter-profiles", action="store_true")
    parser.add_argument("--headful", action="store_true")
    parser.add_argument("--limit-events", type=int, default=None)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    run_backfill(
        start_year=args.start_year,
        end_year=args.end_year,
        since_date=args.since_date,
        max_date=args.max_date,
        overwrite=args.overwrite,
        skip_fighter_profiles=args.skip_fighter_profiles,
        headless=not args.headful,
        limit_events=args.limit_events,
    )


if __name__ == "__main__":
    main()
