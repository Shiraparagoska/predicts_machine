# Raw data

## Files to use

| File | Role |
|------|------|
| **data.csv** | Main table: fighters, date, winner, weight, career averages |
| **raw_total_fight_data.csv** | Per-fight stats (`;` separated) — merged automatically |
| **ufcstats_master_2021_2026.csv** | Scraper-generated completed fights from UFCStats (master rows) |
| **ufcstats_fight_totals_2021_2026.csv** | Scraper-generated per-fight totals from UFCStats |

## Ignored by ETL (safe to keep in folder)

| File | Why |
|------|-----|
| **preprocessed_data.csv** | No fighter names / dates — only encoded features |
| **ufc_sample.csv** | Synthetic demo — skipped when `data.csv` is present |

## Optional

- **ufc-master.csv** — same as `data.csv` in many downloads; if both exist, `data.csv` is preferred.
- **Additional master/totals CSVs** — ETL merges multiple compatible sources and deduplicates by date + red/blue fighters.

## UFCStats refresh

Backfill or refresh completed fights directly from `ufcstats.com`:

```powershell
python scripts\scrape_ufcstats_backfill.py --since-date 2021-03-21 --end-year 2026
```

One-command scrape + retrain:

```powershell
python scripts\retrain.py --since-date 2021-03-21 --end-year 2026
```

Do not commit large CSVs to git.
