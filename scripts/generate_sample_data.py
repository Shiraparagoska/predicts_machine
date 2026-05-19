"""Generate synthetic UFC-style CSV for pipeline smoke tests."""

from __future__ import annotations

import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FIRST_NAMES = [
    "Alex", "Jordan", "Chris", "Sam", "Max", "Leo", "Ivan", "Omar",
    "Ken", "Ray", "Vik", "Dan", "Pat", "Nick", "Sean",
]
LAST_NAMES = [
    "Silva", "Lee", "Cole", "Stone", "Reed", "Fox", "Wolf", "King",
    "Hayes", "Brooks", "Grant", "Cross", "Vale", "North", "West",
]
WEIGHTS = ["Flyweight", "Bantamweight", "Featherweight", "Lightweight", "Welterweight", "Middleweight"]


def _name() -> str:
    return f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"


def main() -> None:
    random.seed(42)
    fighters = [_name() for _ in range(80)]
    fighters = list(dict.fromkeys(fighters))

    rows = []
    date = datetime(2015, 1, 1)
    for i in range(1200):
        date += timedelta(days=random.randint(4, 25))
        fa, fb = random.sample(fighters, 2)
        mins = random.choice([7.5, 12.5, 15.0, 20.0])
        r_sig = random.randint(20, 80)
        b_sig = random.randint(20, 80)
        winner = fa if random.random() < 0.55 else fb
        method = random.choice(["KO/TKO", "Submission", "Decision"])
        rows.append(
            {
                "R_fighter": fa,
                "B_fighter": fb,
                "Date": date.strftime("%Y-%m-%d"),
                "Winner": winner,
                "Weight_class": random.choice(WEIGHTS),
                "title_bout": random.random() < 0.08,
                "number_of_rounds": random.choice([3, 3, 3, 5]),
                "finish": method,
                "R_sig_str_land": r_sig,
                "B_sig_str_land": b_sig,
                "R_sig_str_att": int(r_sig * random.uniform(1.2, 1.8)),
                "B_sig_str_att": int(b_sig * random.uniform(1.2, 1.8)),
                "R_sig_str_absorbed": b_sig,
                "B_sig_str_absorbed": r_sig,
                "R_td_land": random.randint(0, 5),
                "B_td_land": random.randint(0, 5),
                "R_td_att": random.randint(0, 8),
                "B_td_att": random.randint(0, 8),
                "R_sub_att": random.randint(0, 3),
                "B_sub_att": random.randint(0, 3),
                "R_ctrl": random.randint(0, 300),
                "B_ctrl": random.randint(0, 300),
                "R_kd": random.randint(0, 2),
                "B_kd": random.randint(0, 2),
                "R_age": random.randint(24, 38),
                "B_age": random.randint(24, 38),
                "R_height_cm": random.randint(165, 195),
                "B_height_cm": random.randint(165, 195),
                "R_reach_cm": random.randint(170, 200),
                "B_reach_cm": random.randint(170, 200),
                "fight_time_min": mins,
            }
        )

    out = ROOT / "data" / "raw" / "ufc_sample.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {len(rows)} fights to {out}")


if __name__ == "__main__":
    main()
