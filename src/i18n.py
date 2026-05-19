"""UI and chart labels (RU / EN)."""

from __future__ import annotations

MESSAGES: dict[str, dict[str, str]] = {
    "app_title": {
        "ru": "UFC — прогноз исхода боя",
        "en": "UFC — fight outcome predictor",
    },
    "fighter_a": {"ru": "Боец A", "en": "Fighter A"},
    "fighter_b": {"ru": "Боец B", "en": "Fighter B"},
    "weight_class": {"ru": "Весовая категория", "en": "Weight class"},
    "rounds": {"ru": "Число раундов", "en": "Number of rounds"},
    "title_fight": {"ru": "Титульный бой", "en": "Title fight"},
    "odds_a": {"ru": "Коэффициент на A (decimal)", "en": "Odds on A (decimal)"},
    "odds_b": {"ru": "Коэффициент на B (decimal)", "en": "Odds on B (decimal)"},
    "calculate": {"ru": "Рассчитать", "en": "Calculate"},
    "model_prob": {"ru": "Вероятность модели", "en": "Model probability"},
    "market_prob": {"ru": "Вероятность рынка (из коэфф.)", "en": "Market probability (from odds)"},
    "edge": {"ru": "Edge (модель − рынок)", "en": "Edge (model − market)"},
    "disclaimer": {
        "ru": (
            "Это аналитический инструмент для исследования, а не совет по ставкам. "
            "Вероятности калибруются на истории, но MMA остаётся высокодисперсионным спортом."
        ),
        "en": (
            "This is a research analytics tool, not betting advice. "
            "Probabilities are calibrated on history, but MMA remains high-variance."
        ),
    },
    "locale": {"ru": "Язык", "en": "Language"},
    "no_data": {
        "ru": "Нет обученной модели. Запустите: python scripts/train_model.py",
        "en": "No trained model. Run: python scripts/train_model.py",
    },
    "tab_probs": {"ru": "Вероятности", "en": "Probabilities"},
    "tab_charts": {"ru": "Графики", "en": "Charts"},
    "tab_factors": {"ru": "Факторы (SHAP)", "en": "Factors (SHAP)"},
}


def t(key: str, locale: str = "ru") -> str:
    entry = MESSAGES.get(key, {})
    return entry.get(locale, entry.get("ru", key))
