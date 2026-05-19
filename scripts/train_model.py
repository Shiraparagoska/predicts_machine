"""Full pipeline: ETL -> features -> train."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.config import load_config, project_root
from src.etl.load_kaggle import run_etl
from src.features.build_dataset import build_fight_features
from src.train.train_lgbm import train_and_evaluate


def main() -> None:
    cfg = load_config()
    root = project_root()
    raw = root / cfg["paths"]["raw_dir"]
    if not list(raw.glob("*.csv")):
        print("No CSV in data/raw — generating sample data...")
        from scripts.generate_sample_data import main as gen

        gen()

    print("ETL...")
    paths = run_etl()
    print("Saved:", paths)

    fights = pd.read_parquet(paths["fights"])
    fight_stats = pd.read_parquet(paths["fight_stats"])
    fighters = pd.read_parquet(paths["fighters"])

    print("Building features...")
    features = build_fight_features(
        fights, fight_stats, fighters, processed_dir=root / cfg["paths"]["processed_dir"]
    )
    print(f"Feature matrix: {features.shape}")

    print("Training...")
    summary = train_and_evaluate(features)
    print("Done. Fold metrics:", summary["fold_metrics"])
    print("OOF calibrated:", summary["oof_calibrated"])


if __name__ == "__main__":
    main()
