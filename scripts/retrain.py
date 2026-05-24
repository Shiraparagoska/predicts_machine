"""Manual update flow: scrape UFCStats, retrain, then smoke-test."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.scrape_ufcstats_backfill import run_backfill
from scripts.smoke_test import main as smoke_test_main
from scripts.train_model import main as train_main


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-scrape", action="store_true")
    parser.add_argument("--skip-smoke", action="store_true")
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
    if not args.skip_scrape:
        print("Scraping UFCStats completed fights...")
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

    print("Training model...")
    train_main()

    if not args.skip_smoke:
        print("Running smoke test...")
        smoke_test_main()


if __name__ == "__main__":
    main()
