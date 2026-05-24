"""Streamlit UI for UFC fight predictions."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st

from src.i18n import t
from src.predict.explain import shap_contributions
from src.predict.predict import FightPredictor
from src.ui.methodology import render_sidebar_reference
from src.ui.narrative import build_prediction_narrative
from src.viz.fight_report import generate_fight_report

st.set_page_config(page_title="UFC Predictor", layout="wide")

locale = st.sidebar.selectbox(
    "Language / Язык",
    ["ru", "en"],
    format_func=lambda x: "Русский" if x == "ru" else "English",
)
render_sidebar_reference(locale)

st.title(t("app_title", locale))

models_dir = ROOT / "data" / "models" / "lgbm.pkl"
if not models_dir.exists():
    st.error(t("no_data", locale))
    st.stop()

predictor = FightPredictor()
fighters = predictor.list_fighters()
weights = predictor.list_weight_classes() or ["Middleweight"]

col1, col2 = st.columns(2)
with col1:
    fighter_a = st.selectbox(t("fighter_a", locale), fighters, index=0)
with col2:
    fighter_b = st.selectbox(t("fighter_b", locale), fighters, index=min(1, len(fighters) - 1))

weight_class = st.selectbox(t("weight_class", locale), weights)
rounds = st.selectbox(t("rounds", locale), [3, 5], index=0)
is_title = st.checkbox(t("title_fight", locale))

st.subheader("Odds (optional)")
oc1, oc2 = st.columns(2)
with oc1:
    odds_a = st.number_input(t("odds_a", locale), min_value=1.01, value=1.91, step=0.01)
with oc2:
    odds_b = st.number_input(t("odds_b", locale), min_value=1.01, value=1.91, step=0.01)
use_odds = st.checkbox("Compare with market / Сравнить с рынком", value=True)

if st.button(t("calculate", locale), type="primary"):
    oa, ob = (odds_a, odds_b) if use_odds else (None, None)
    result = predictor.predict(fighter_a, fighter_b, weight_class, is_title, rounds)
    pa, pb = result["prob_a"], result["prob_b"]

    c1, c2, c3 = st.columns(3)
    c1.metric(f"{fighter_a}", f"{pa:.1%}")
    c2.metric(f"{fighter_b}", f"{pb:.1%}")
    c3.metric("Elo P(A)", f"{result['elo_prob_a']:.1%}")

    market_a, market_b = None, None
    if use_odds and oa and ob:
        market_a, market_b = predictor.implied_probs(oa, ob)
        st.write(
            f"**{t('market_prob', locale)}:** {fighter_a} {market_a:.1%} | {fighter_b} {market_b:.1%}"
        )
        st.write(
            f"**{t('edge', locale)}:** {fighter_a} {pa - market_a:+.1%} | {fighter_b} {pb - market_b:+.1%}"
        )

    out_dir = ROOT / "outputs" / "fight_reports" / f"{fighter_a}_vs_{fighter_b}".replace(" ", "_")
    generate_fight_report(
        predictor, fighter_a, fighter_b, weight_class, is_title, rounds, oa, ob, out_dir, locale
    )

    shap_df = shap_contributions(predictor, result["feature_row"])

    tab1, tab2, tab3 = st.tabs(
        [t("tab_charts", locale), t("tab_probs", locale), t("tab_factors", locale)]
    )
    with tab1:
        chart_caps = {
            "model_vs_market.png": (
                "Модель vs рынок"
                if locale == "ru"
                else "Model vs market"
            ),
            "radar.png": (
                "Радар преимуществ A"
                if locale == "ru"
                else "Radar — A profile"
            ),
        }
        for img in sorted(out_dir.glob("*.png")):
            st.image(str(img), caption=chart_caps.get(img.name, img.name))
    with tab2:
        st.progress(pa, text=f"{fighter_a} {pa:.1%}")
        st.progress(pb, text=f"{fighter_b} {pb:.1%}")
    with tab3:
        shap_chart = shap_df.set_index("feature")[["shap"]]
        st.bar_chart(shap_chart)

    st.divider()
    narrative_title = "Разбор прогноза" if locale == "ru" else "Prediction summary"
    st.subheader(narrative_title)
    narrative = build_prediction_narrative(
        locale,
        fighter_a,
        fighter_b,
        pa,
        pb,
        result["elo_prob_a"],
        shap_df,
        weight_class,
        is_title,
        rounds,
        market_a=market_a,
        market_b=market_b,
    )
    st.markdown(narrative)

st.caption(t("disclaimer", locale))
