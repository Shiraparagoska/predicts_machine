from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.predict.predict import FightPredictor


def _radar_chart(
    sa: dict,
    sb: dict,
    labels: list[str],
    keys: list[str],
    out_path: Path,
    title: str,
) -> None:
    a_vals = [sa[k] for k in keys]
    b_vals = [sb[k] for k in keys]
    max_v = max(a_vals + b_vals + [1e-6])
    a_vals = [v / max_v for v in a_vals]
    b_vals = [v / max_v for v in b_vals]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]
    a_vals += a_vals[:1]
    b_vals += b_vals[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.plot(angles, a_vals, "o-", label="A")
    ax.fill(angles, a_vals, alpha=0.15)
    ax.plot(angles, b_vals, "o-", label="B")
    ax.fill(angles, b_vals, alpha=0.15)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_title(title)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_fight_report(
    predictor: FightPredictor,
    fighter_a: str,
    fighter_b: str,
    weight_class: str,
    is_title: bool,
    num_rounds: int,
    odds_a: float | None,
    odds_b: float | None,
    out_dir: Path,
    locale: str = "ru",
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    result = predictor.predict(fighter_a, fighter_b, weight_class, is_title, num_rounds)
    prob_a, prob_b = result["prob_a"], result["prob_b"]

    # Model vs market bar
    labels = ["A", "B"]
    model_vals = [prob_a * 100, prob_b * 100]
    market_vals = None
    if odds_a and odds_b and odds_a > 1 and odds_b > 1:
        ma, mb = predictor.implied_probs(odds_a, odds_b)
        market_vals = [ma * 100, mb * 100]

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(2)
    w = 0.35
    ax.bar(x - w / 2, model_vals, w, label="Model")
    if market_vals:
        ax.bar(x + w / 2, market_vals, w, label="Market")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("%")
    title = "Модель vs рынок" if locale == "ru" else "Model vs market"
    ax.set_title(title)
    ax.legend()
    ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(out_dir / "model_vs_market.png", dpi=150)
    plt.close(fig)

    # Simple radar from diff features (proxy profiles)
    row = result["feature_row"].iloc[0]
    sa = {
        "striking": max(0, row.get("diff_striker_score", 0)),
        "grappling": max(0, row.get("diff_grappler_score", 0)),
        "elo": max(0, row.get("diff_elo", 0)),
        "form": max(0, row.get("diff_win_rate_last5", 0)),
        "exp": max(0, row.get("diff_total_fights", 0)),
    }
    sb = {k: max(0, -v) for k, v in sa.items()}
    _radar_chart(
        sa,
        sb,
        ["Strike", "Grapple", "Elo", "Form", "Exp"],
        list(sa.keys()),
        out_dir / "radar.png",
        fighter_a + " vs " + fighter_b,
    )

    summary = {
        "prob_a": prob_a,
        "prob_b": prob_b,
        "elo_prob_a": result["elo_prob_a"],
        "out_dir": str(out_dir),
    }
    with (out_dir / "summary.txt").open("w", encoding="utf-8") as f:
        f.write(f"{fighter_a}: {prob_a:.1%}\n{fighter_b}: {prob_b:.1%}\n")
        f.write(f"Elo P(A): {result['elo_prob_a']:.1%}\n")
        if market_vals:
            f.write(f"Market P(A): {market_vals[0]/100:.1%}\n")
            f.write(f"Edge A: {prob_a - market_vals[0]/100:+.1%}\n")
    return summary
