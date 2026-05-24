"""Reference help for sidebar — methods, metrics, features, charts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.config import load_config, project_root

FEATURE_LABELS: dict[str, dict[str, str]] = {
    "diff_age_years": {"ru": "Возраст (A − B)", "en": "Age (A − B)"},
    "diff_height_cm": {"ru": "Рост, см", "en": "Height, cm"},
    "diff_reach_cm": {"ru": "Размах рук, см", "en": "Reach, cm"},
    "diff_wins": {"ru": "Побед в карьере", "en": "Career wins"},
    "diff_losses": {"ru": "Поражений", "en": "Career losses"},
    "diff_total_fights": {"ru": "Всего боёв", "en": "Total fights"},
    "diff_win_streak": {"ru": "Серия побед", "en": "Win streak"},
    "diff_win_rate_career": {"ru": "% побед за карьеру", "en": "Career win rate"},
    "diff_win_rate_last5": {"ru": "% побед в последних 5", "en": "Win rate last 5"},
    "diff_sig_str_land_per_min": {"ru": "Знач. удары/мин", "en": "Sig. strikes landed/min"},
    "diff_sig_str_acc": {"ru": "Точность ударов", "en": "Strike accuracy"},
    "diff_sig_str_absorbed_per_min": {"ru": "Пропущено ударов/мин", "en": "Strikes absorbed/min"},
    "diff_knockdowns_per_min": {"ru": "Нокдауны/мин", "en": "Knockdowns/min"},
    "diff_striker_score": {"ru": "Сводный страйкинг", "en": "Striker score"},
    "diff_td_avg": {"ru": "Тейкдауны/мин", "en": "Takedowns/min"},
    "diff_td_acc": {"ru": "Точность TD", "en": "TD accuracy"},
    "diff_td_def": {"ru": "Защита от TD", "en": "TD defense"},
    "diff_sub_att_per15": {"ru": "Сабмишены/15 мин", "en": "Sub attempts/15 min"},
    "diff_grappler_score": {"ru": "Сводный грэпплинг", "en": "Grappler score"},
    "diff_ko_win_rate": {"ru": "% побед нокаутом", "en": "KO win rate"},
    "diff_sub_win_rate": {"ru": "% побед сабмишеном", "en": "Sub win rate"},
    "diff_elo": {"ru": "Рейтинг Elo", "en": "Elo rating"},
    "diff_layoff_days": {"ru": "Дней без боёв", "en": "Layoff days"},
    "diff_control_time_per_min": {"ru": "Контроль/мин", "en": "Control time/min"},
    "is_title": {"ru": "Титульный бой", "en": "Title fight"},
    "is_5_rounds": {"ru": "Бой на 5 раундов", "en": "5-round fight"},
    "weight_class_te": {"ru": "Сила весовой", "en": "Weight-class strength"},
}


def _load_metrics(models_dir: Path) -> dict[str, Any] | None:
    path = models_dir / "metrics.json"
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _data_summary(root: Path) -> tuple[int | None, int | None, int | None]:
    path = root / "data" / "processed" / "fights.parquet"
    if not path.exists():
        return None, None, None
    fights = pd.read_parquet(path)
    return (
        int(fights["fight_date"].dt.year.min()),
        int(fights["fight_date"].dt.year.max()),
        len(fights),
    )


def render_sidebar_reference(locale: str = "ru") -> None:
    """Compact help in the left sidebar."""
    ru = locale == "ru"
    root = project_root()
    cfg = load_config()
    metrics = _load_metrics(root / cfg["paths"]["models_dir"])
    y_min, y_max, n_fights = _data_summary(root)

    st.sidebar.markdown("---")
    st.sidebar.header("📖 Справка" if ru else "📖 Reference")

    with st.sidebar.expander("Методы" if ru else "Methods", expanded=False):
        text = (
            """
**Данные** — история UFC (имена, дата, исход, статы боя).

**Point-in-time** — только бои *до* даты прогноза.

**Признаки** — разности A минус B (страйкинг, грэпплинг, форма, Elo, физика) + контекст веса/титула.

**Модель** — LightGBM, калибровка, симметрия A↔B.

**Проверка** — walk-forward по годам.

**SHAP** — вклад признаков в этот бой.
            """
            if ru
            else """
**Data** — UFC fight history.

**Point-in-time** — stats before fight date only.

**Features** — A minus B gaps + context.

**Model** — LightGBM + calibration + symmetric corners.

**Validation** — walk-forward by year.

**SHAP** — feature contributions.
            """
        )
        st.markdown(text)
        if y_min and y_max:
            st.caption(f"{n_fights} боёв, {y_min}–{y_max}")

    with st.sidebar.expander("Метрики обучения" if ru else "Training metrics", expanded=False):
        if metrics:
            oof = metrics.get("oof_calibrated", {})
            st.markdown(
                f"**OOF:** log loss {oof.get('log_loss', 0):.3f}, "
                f"acc {oof.get('accuracy', 0):.1%}"
            )
            for fold in metrics.get("fold_metrics", []):
                y = fold["val_year"]
                lg = fold["lgbm"]
                st.caption(f"{y}: LGBM loss {lg['log_loss']:.3f}, acc {lg['accuracy']:.1%}")
        else:
            st.caption("Нет metrics.json — запустите train_model.py")

    with st.sidebar.expander("Параметры боя" if ru else "Fight parameters", expanded=False):
        cols = (
            metrics.get("feature_columns", [])
            if metrics
            else cfg["features"]["diff_columns"] + cfg["features"]["context_columns"]
        )
        for col in cols[:12]:
            st.caption(f"• {FEATURE_LABELS.get(col, {}).get(locale, col)}")
        if len(cols) > 12:
            st.caption(f"… +{len(cols) - 12}")

    with st.sidebar.expander("Графики" if ru else "Charts", expanded=False):
        if ru:
            st.markdown(
                """
**model_vs_market** — модель vs букмекер.

**radar** — профиль A: страйкинг, грэпплинг, Elo, форма, опыт.

**SHAP** — что сдвинуло прогноз.

**log_loss_by_year** — качество по годам.

**calibration** — калибровка 60%≈60% побед.
                """
            )
        else:
            st.markdown(
                """
**model_vs_market** — model vs odds.

**radar** — A profile axes.

**SHAP** — drivers.

**log_loss_by_year** — yearly quality.

**calibration** — reliability curve.
                """
            )
