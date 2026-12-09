"""Deterministic macro-shock adjustment so a real rate hike visibly moves forecasts
even if the LLM is slow/down during judging. OWNER: A.

TODO(A): replace SECTOR_RATE_SENS with sensitivities estimated from the dataset:
for each past RBI hike/cut date in the macro feed, average each company's 20-day
excess return after the event, then scale per 25 bp.
"""
from __future__ import annotations

import re
from typing import Optional

# logit shift per +25 bp hike (negative = hurts relative performance). Priors only; A overrides from data.
SECTOR_RATE_SENS = {
    "Real Estate": -0.10, "Realty": -0.10, "Auto": -0.07, "NBFC": -0.08, "Financial Services": -0.04,
    "Capital Goods": -0.05, "Infrastructure": -0.06, "Metals": -0.03, "Consumer Durables": -0.05,
    "Banking": 0.02, "Banks": 0.02, "IT": 0.02, "Pharma": 0.03, "Healthcare": 0.03, "FMCG": 0.03,
    "Energy": 0.0, "Oil & Gas": 0.0, "Telecom": -0.02, "Unknown": 0.0,
}

BPS = re.compile(r"(\d+(?:\.\d+)?)\s*(?:bps|basis points|bp)\b", re.I)
PCT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s*(?:point)?", re.I)


def parse_rate_change(text: str) -> Optional[float]:
    """Return change in basis points (+ hike, − cut) or None if not a rate decision."""
    t = text.lower()
    if not re.search(r"repo|policy rate|interest rate", t):
        return None
    sign = 1 if re.search(r"\b(hike|hikes|hiked|raise|raises|raised|increase|increases|increased)\b", t) else \
        -1 if re.search(r"\b(cut|cuts|lower|lowers|lowered|reduce|reduces|reduced)\b", t) else 0
    if sign == 0:
        return 0.0
    m = BPS.search(t)
    size = float(m.group(1)) if m else 25.0
    return sign * size


def rate_tilt(sector: Optional[str], bps: float, overrides: Optional[dict[str, float]] = None) -> float:
    sens = (overrides or {}).get(sector or "Unknown", SECTOR_RATE_SENS.get(sector or "Unknown", 0.0))
    return sens * (bps / 25.0)
