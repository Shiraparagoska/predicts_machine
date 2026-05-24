"""Quick pipeline check: models exist, predict + charts work."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.predict.predict import FightPredictor
from src.predict.explain import shap_contributions
from src.viz.fight_report import generate_fight_report


def main() -> None:
    model_path = ROOT / "data" / "models" / "lgbm.pkl"
    if not model_path.exists():
        print("No model — run: python scripts/train_model.py")
        raise SystemExit(1)

    p = FightPredictor()
    fighters = p.list_fighters()
    if len(fighters) < 2:
        print("Not enough fighters in dataset")
        raise SystemExit(1)

    a, b = fighters[0], fighters[1]
    wc = p.list_weight_classes()[0] if p.list_weight_classes() else "Middleweight"
    result = p.predict(a, b, wc, False, 3)
    print(f"Predict OK: {a} vs {b} -> P(A)={result['prob_a']:.1%}")

    shap_df = shap_contributions(p, result["feature_row"], top_n=5)
    print("SHAP top:", ", ".join(f"{r.feature}:{r.shap:+.3f}" for r in shap_df.itertuples()))

    out = ROOT / "outputs" / "fight_reports" / "_smoke"
    generate_fight_report(p, a, b, wc, False, 3, 1.91, 1.91, out, "ru")
    charts = list(out.glob("*.png"))
    print(f"Charts OK: {[c.name for c in charts]}")
    print("All smoke checks passed.")


if __name__ == "__main__":
    main()
