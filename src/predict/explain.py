from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from src.predict.predict import FightPredictor


def shap_contributions(
    predictor: FightPredictor,
    feature_row: pd.DataFrame,
    top_n: int = 12,
) -> pd.DataFrame:
    """Top signed SHAP values for P(fighter A wins) on this matchup."""
    explainer = shap.TreeExplainer(predictor.model)
    values = explainer.shap_values(feature_row)
    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values).reshape(-1)

    names = feature_row.columns.tolist()
    df = pd.DataFrame({"feature": names, "shap": values})
    df["abs_shap"] = df["shap"].abs()
    df = df.sort_values("abs_shap", ascending=False).head(top_n)
    return df.sort_values("shap")
