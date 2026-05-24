from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Callable

from bs4 import BeautifulSoup
from dateutil import parser as date_parser
import pandas as pd


@dataclass(slots=True)
class EventMeta:
    name: str
    date: pd.Timestamp
    location: str
    event_url: str


def _soup(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, "html.parser")


def _text(node: object | None) -> str:
    if node is None:
        return ""
    return str(getattr(node, "get_text", lambda *_a, **_k: "")(" ", strip=True)).strip()


def _parse_mmss(text: str) -> float | None:
    m = re.fullmatch(r"(\d+):(\d{2})", text.strip())
    if not m:
        return None
    return int(m.group(1)) + int(m.group(2)) / 60.0


def _parse_control_seconds(text: str) -> int | None:
    mins = _parse_mmss(text)
    return None if mins is None else int(round(mins * 60))


def _parse_landed_attempted(text: str) -> tuple[int | None, int | None]:
    m = re.fullmatch(r"(\d+)\s+of\s+(\d+)", text.strip(), flags=re.IGNORECASE)
    if not m:
        return None, None
    return int(m.group(1)), int(m.group(2))


def _parse_round_schedule(text: str) -> list[int]:
    m = re.search(r"\(([^)]+)\)", text)
    if not m:
        return []
    out: list[int] = []
    for item in m.group(1).split("-"):
        try:
            out.append(int(item))
        except ValueError:
            continue
    return out


def _elapsed_minutes(round_num: int, round_time: str, time_format: str) -> float:
    round_lengths = _parse_round_schedule(time_format)
    current = _parse_mmss(round_time) or 0.0
    if not round_lengths:
        return (round_num - 1) * 5.0 + current
    return float(sum(round_lengths[: max(round_num - 1, 0)]) + current)


def _parse_inches_text(text: str) -> float | None:
    if not text:
        return None
    feet_match = re.fullmatch(r"(\d+)'\s*(\d+)\"", text.strip())
    if feet_match:
        inches = int(feet_match.group(1)) * 12 + int(feet_match.group(2))
        return round(inches * 2.54, 2)
    inch_match = re.fullmatch(r"(\d+(?:\.\d+)?)\"", text.strip())
    if inch_match:
        return round(float(inch_match.group(1)) * 2.54, 2)
    return None


def _parse_age_years(dob_text: str, as_of_date: pd.Timestamp) -> float | None:
    if not dob_text:
        return None
    try:
        dob = pd.Timestamp(date_parser.parse(dob_text))
    except (ValueError, TypeError, OverflowError):
        return None
    return round((as_of_date - dob).days / 365.25, 2)


def _split_pair_cell(td) -> tuple[str | None, str | None]:
    parts = [_text(p) for p in td.select("p.b-fight-details__table-text")]
    if len(parts) >= 2:
        return parts[0] or None, parts[1] or None
    text = _text(td)
    return text or None, None


def parse_events_index(
    html: str,
    *,
    start_year: int | None = None,
    end_year: int | None = None,
    since_date: pd.Timestamp | None = None,
    max_date: pd.Timestamp | None = None,
) -> list[EventMeta]:
    soup = _soup(html)
    rows = [
        row
        for row in soup.select("tr.b-statistics__table-row")
        if row.select_one("a[href*='event-details/']")
    ]

    events: list[EventMeta] = []
    for row in rows:
        link = row.select_one("a[href*='event-details/']")
        date_span = row.select_one("span.b-statistics__date")
        date_value = pd.Timestamp(date_parser.parse(_text(date_span)))
        if max_date is not None and date_value > max_date:
            continue
        if end_year is not None and date_value.year > end_year:
            continue
        if since_date is not None and date_value < since_date:
            break
        if start_year is not None and date_value.year < start_year:
            break
        cols = row.select("td")
        location = _text(cols[1]) if len(cols) > 1 else ""
        events.append(
            EventMeta(
                name=_text(link),
                date=date_value,
                location=location,
                event_url=link.get("href", ""),
            )
        )
    return events


def parse_event_page(html: str) -> list[str]:
    soup = _soup(html)
    return list(dict.fromkeys(a.get("href", "") for a in soup.select("a[href*='fight-details/']") if a.get("href")))


def parse_fighter_profile(html: str, *, as_of_date: pd.Timestamp) -> dict[str, float | None]:
    soup = _soup(html)
    items = [_text(x) for x in soup.select("li.b-list__box-list-item")]
    mapping: dict[str, str] = {}
    for item in items:
        if ":" not in item:
            continue
        key, value = item.split(":", 1)
        mapping[key.strip().lower()] = value.strip()

    return {
        "height_cm": _parse_inches_text(mapping.get("height", "")),
        "reach_cm": _parse_inches_text(mapping.get("reach", "")),
        "age": _parse_age_years(mapping.get("dob", ""), as_of_date),
    }


def _parse_fight_metadata(soup: BeautifulSoup) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for item in soup.select("i.b-fight-details__text-item, i.b-fight-details__text-item_first"):
        text = _text(item)
        if ":" not in text:
            continue
        key, value = text.split(":", 1)
        mapping[key.strip().lower()] = value.strip()
    return mapping


def _clean_weight_class(title: str) -> str:
    cleaned = re.sub(r"\b(UFC|Interim|Title|Bout)\b", "", title, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -")
    return cleaned or "Unknown"


def _parse_num_rounds(time_format: str, fallback_round: int) -> int:
    m = re.search(r"(\d+)\s*Rnd", time_format, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    return fallback_round


def _parse_totals_row(soup: BeautifulSoup) -> dict[str, object]:
    table = soup.select("table.b-fight-details__table")
    if not table:
        raise ValueError("Fight page missing totals table")
    row = next(
        (tr for tr in table[0].select("tr.b-fight-details__table-row") if tr.select("td")),
        None,
    )
    if row is None:
        raise ValueError("Fight page missing totals row")

    cells = row.select("td")
    if len(cells) < 10:
        raise ValueError("Unexpected totals row shape")

    fighters = _split_pair_cell(cells[0])
    kd = _split_pair_cell(cells[1])
    sig = _split_pair_cell(cells[2])
    td = _split_pair_cell(cells[5])
    sub_att = _split_pair_cell(cells[7])
    ctrl = _split_pair_cell(cells[9])

    sig_a_land, sig_a_att = _parse_landed_attempted(sig[0] or "")
    sig_b_land, sig_b_att = _parse_landed_attempted(sig[1] or "")
    td_a_land, td_a_att = _parse_landed_attempted(td[0] or "")
    td_b_land, td_b_att = _parse_landed_attempted(td[1] or "")

    return {
        "R_fighter": fighters[0],
        "B_fighter": fighters[1],
        "R_KD": int(kd[0]) if kd[0] and kd[0].isdigit() else None,
        "B_KD": int(kd[1]) if kd[1] and kd[1].isdigit() else None,
        "R_sig_str_land": sig_a_land,
        "B_sig_str_land": sig_b_land,
        "R_sig_str_att": sig_a_att,
        "B_sig_str_att": sig_b_att,
        "R_sig_str_absorbed": sig_b_land,
        "B_sig_str_absorbed": sig_a_land,
        "R_td_land": td_a_land,
        "B_td_land": td_b_land,
        "R_td_att": td_a_att,
        "B_td_att": td_b_att,
        "R_sub_att": int(sub_att[0]) if sub_att[0] and sub_att[0].isdigit() else None,
        "B_sub_att": int(sub_att[1]) if sub_att[1] and sub_att[1].isdigit() else None,
        "R_ctrl_time_sec": _parse_control_seconds(ctrl[0] or ""),
        "B_ctrl_time_sec": _parse_control_seconds(ctrl[1] or ""),
    }


def parse_fight_page(
    html: str,
    *,
    event: EventMeta,
    fight_url: str,
    get_profile: Callable[[str, pd.Timestamp], dict[str, float | None]] | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    soup = _soup(html)
    fighters = [_text(x) for x in soup.select("h3.b-fight-details__person-name")]
    statuses = [_text(x).upper() for x in soup.select("i.b-fight-details__person-status")]
    profile_urls = [a.get("href", "") for a in soup.select("a.b-link.b-fight-details__person-link")]
    metadata = _parse_fight_metadata(soup)
    fight_title = _text(soup.select_one("i.b-fight-details__fight-title"))
    totals = _parse_totals_row(soup)

    if len(fighters) != 2:
        raise ValueError(f"Could not parse fighters from {fight_url}")

    winner_name: str | None
    if len(statuses) >= 2 and statuses[0] == "W":
        winner_name = fighters[0]
    elif len(statuses) >= 2 and statuses[1] == "W":
        winner_name = fighters[1]
    else:
        winner_name = None

    round_num = int(metadata.get("round", "3"))
    round_time = metadata.get("time", "5:00")
    time_format = metadata.get("time format", "")
    weight_class = _clean_weight_class(fight_title)
    title_bout = "title" in fight_title.lower()

    profile_a = get_profile(profile_urls[0], event.date) if get_profile and len(profile_urls) >= 1 else {}
    profile_b = get_profile(profile_urls[1], event.date) if get_profile and len(profile_urls) >= 2 else {}

    master = {
        "R_fighter": fighters[0],
        "B_fighter": fighters[1],
        "Date": event.date.date().isoformat(),
        "Winner": winner_name if winner_name else "Draw",
        "Weight_class": weight_class,
        "title_bout": title_bout,
        "number_of_rounds": _parse_num_rounds(time_format, round_num),
        "finish": metadata.get("method", ""),
        "fight_time_min": round(_elapsed_minutes(round_num, round_time, time_format), 3),
        "R_age": profile_a.get("age"),
        "B_age": profile_b.get("age"),
        "R_height_cm": profile_a.get("height_cm"),
        "B_height_cm": profile_b.get("height_cm"),
        "R_reach_cm": profile_a.get("reach_cm"),
        "B_reach_cm": profile_b.get("reach_cm"),
        "event_name": event.name,
        "location": event.location,
        "event_url": event.event_url,
        "fight_url": fight_url,
        **totals,
    }

    totals_row = {
        "R_fighter": fighters[0],
        "B_fighter": fighters[1],
        "date": event.date.date().isoformat(),
        "Winner": winner_name if winner_name else "Draw",
        "Fight_type": weight_class,
        "fight_url": fight_url,
        "event_url": event.event_url,
        "R_KD": totals["R_KD"],
        "B_KD": totals["B_KD"],
        "R_SIG_STR": totals["R_sig_str_land"],
        "B_SIG_STR": totals["B_sig_str_land"],
        "R_SIG_STR_ATT": totals["R_sig_str_att"],
        "B_SIG_STR_ATT": totals["B_sig_str_att"],
        "R_TD": totals["R_td_land"],
        "B_TD": totals["B_td_land"],
        "R_TD_ATT": totals["R_td_att"],
        "B_TD_ATT": totals["B_td_att"],
        "R_SUB_ATT": totals["R_sub_att"],
        "B_SUB_ATT": totals["B_sub_att"],
        "R_CTRL": totals["R_ctrl_time_sec"],
        "B_CTRL": totals["B_ctrl_time_sec"],
    }

    return master, totals_row
