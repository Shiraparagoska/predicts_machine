# Raw data

Place UFC CSV files here (e.g. Kaggle `ufc-master.csv`).

Expected columns (aliases supported):

- `R_fighter` / `B_fighter` (or `Red` / `Blue`)
- `Date`
- `Winner`
- `Weight_class`
- Optional: strike/takedown/control stats with `R_` / `B_` prefixes

Do not commit large proprietary dumps. Use `python scripts/generate_sample_data.py` for a smoke-test dataset.
