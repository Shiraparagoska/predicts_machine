"""Short natural-language fight summary (6–7 sentences) for the UI."""

from __future__ import annotations

import pandas as pd

from src.ui.methodology import FEATURE_LABELS


def _label(feature: str, locale: str) -> str:
    return FEATURE_LABELS.get(feature, {}).get(locale, feature)


def _top_factors(shap_df: pd.DataFrame, locale: str, n: int = 3) -> list[tuple[str, float]]:
    if shap_df.empty:
        return []
    df = shap_df.copy()
    if "feature" not in df.columns:
        df = df.reset_index().rename(columns={"index": "feature"})
    df["abs"] = df["shap"].abs()
    top = df.nlargest(n, "abs")
    return [(_label(row["feature"], locale), float(row["shap"])) for _, row in top.iterrows()]


def _factors_for_side(
    shap_df: pd.DataFrame, locale: str, favor_a: bool, n: int = 2
) -> list[str]:
    """Human phrases: what helps the favored fighter."""
    if shap_df.empty:
        return []
    df = shap_df.copy()
    if "feature" not in df.columns:
        df = df.reset_index().rename(columns={"index": "feature"})
    if favor_a:
        sub = df[df["shap"] > 0].nlargest(n, "shap")
    else:
        sub = df[df["shap"] < 0].nsmallest(n, "shap")
    out = []
    for _, row in sub.iterrows():
        out.append(_label(str(row["feature"]), locale))
    return out


def build_prediction_narrative(
    locale: str,
    fighter_a: str,
    fighter_b: str,
    prob_a: float,
    prob_b: float,
    elo_prob_a: float,
    shap_df: pd.DataFrame,
    weight_class: str,
    is_title: bool,
    num_rounds: int,
    market_a: float | None = None,
    market_b: float | None = None,
) -> str:
    ru = locale == "ru"
    margin = abs(prob_a - prob_b)
    favor_a = prob_a >= prob_b
    favorite = fighter_a if favor_a else fighter_b
    underdog = fighter_b if favor_a else fighter_a
    p_fav = max(prob_a, prob_b)
    p_dog = min(prob_a, prob_b)

    if margin < 0.03:
        closeness = "практически равный" if ru else "essentially a toss-up"
    elif margin < 0.08:
        closeness = "небольшой перевес" if ru else "a slight edge"
    else:
        closeness = "заметный перевес" if ru else "a clear edge"

    factors_fav = _factors_for_side(shap_df, locale, favor_a, n=3)
    if factors_fav:
        factors_txt = ", ".join(factors_fav)
    else:
        top = _top_factors(shap_df, locale, 2)
        factors_txt = ", ".join(f for f, _ in top) if top else ("сводные показатели" if ru else "aggregate stats")

    elo_favors_a = elo_prob_a >= 0.5
    elo_name = fighter_a if elo_favors_a else fighter_b
    elo_p = elo_prob_a if elo_favors_a else (1.0 - elo_prob_a)

    ctx_parts = [weight_class]
    if is_title:
        ctx_parts.append("титульный бой" if ru else "title fight")
    if num_rounds >= 5:
        ctx_parts.append("5 раундов" if ru else "5 rounds")
    ctx = ", ".join(ctx_parts)

    sentences: list[str] = []

    if ru:
        sentences.append(
            f"По калиброванной модели **{favorite}** получает **{p_fav:.1%}** шанс на победу "
            f"против **{underdog}** ({p_dog:.1%}) — это {closeness} в матчапе **{fighter_a} — {fighter_b}**."
        )
        sentences.append(
            f"Главные факторы в пользу {favorite}: **{factors_txt}** "
            f"(разности A минус B по истории UFC только до даты прогноза)."
        )
        if (elo_favors_a and favor_a) or (not elo_favors_a and not favor_a):
            sentences.append(
                f"Рейтинг **Elo** согласуется с моделью: у **{elo_name}** около **{elo_p:.1%}** "
                f"ожидаемой победы в паритетной силе."
            )
        else:
            sentences.append(
                f"**Elo** скромнее смотрит на **{fighter_a}** (**{elo_prob_a:.1%}**), "
                f"тогда как бустинг учитывает больше боевых метрик — отсюда расхождение с простым рейтингом."
            )
        if market_a is not None and market_b is not None:
            m_fav = market_a if favor_a else market_b
            m_dog = market_b if favor_a else market_a
            edge = p_fav - m_fav
            if abs(edge) >= 0.05:
                sentences.append(
                    f"Линия букмекера даёт фавориту **{m_fav:.1%}**; модель **{edge:+.1%}** к рынку "
                    f"на стороне {favorite} — возможное расхождение оценок."
                )
            else:
                sentences.append(
                    f"Рынок (**{m_fav:.1%}** / **{m_dog:.1%}**) близок к модели — сильного value-edge нет."
                )
        sentences.append(f"Контекст карты: **{ctx}**.")
        sentences.append(
            "Прогноз построен **LightGBM** (градиентный бустинг) на ~27 признаках, "
            "с **walk-forward**-валидацией по годам и **калибровкой** вероятностей; "
            "вклад признаков для этого боя — на вкладке SHAP."
        )
        sentences.append(
            "Это исследовательская оценка, не совет по ставкам: в MMA возможны апсеты даже при ~70% фаворите."
        )
    else:
        sentences.append(
            f"The calibrated model gives **{favorite}** **{p_fav:.1%}** to beat **{underdog}** "
            f"({p_dog:.1%}) — {closeness} for **{fighter_a} vs {fighter_b}**."
        )
        sentences.append(
            f"Key drivers for {favorite}: **{factors_txt}** "
            f"(A minus B gaps from UFC history strictly before fight date)."
        )
        if (elo_favors_a and favor_a) or (not elo_favors_a and not favor_a):
            sentences.append(
                f"**Elo** aligns with the model: **{elo_name}** at about **{elo_p:.1%}** expected win rate."
            )
        else:
            sentences.append(
                f"**Elo** is lower on **{fighter_a}** (**{elo_prob_a:.1%}**) while boosting uses richer fight stats."
            )
        if market_a is not None and market_b is not None:
            m_fav = market_a if favor_a else market_b
            edge = p_fav - m_fav
            if abs(edge) >= 0.05:
                sentences.append(
                    f"The market prices the favorite at **{m_fav:.1%}**; model edge **{edge:+.1%}** toward {favorite}."
                )
            else:
                sentences.append("Market implied probabilities are close to the model — no large edge.")
        sentences.append(f"Card context: **{ctx}**.")
        sentences.append(
            "Built with **LightGBM**, ~27 features, **walk-forward** year validation, and **probability calibration**; "
            "see the SHAP tab for this fight."
        )
        sentences.append(
            "Research use only — MMA upsets happen even when a fighter is ~70% on paper."
        )

    # Keep 6–7 sentences
    return "\n\n".join(sentences[:7])
