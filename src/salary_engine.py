"""
salary_engine.py
1. Dataset lookup       — base min/median/max
2. City multiplier      — Bangalore, Mumbai, etc.
3. Skill premium        — +8% if 3+ high-demand skills
4. Currency conversion  — via USD base
5. Confidence score     — how reliable is this estimate
"""

from __future__ import annotations
from dataclasses import dataclass
from config import DEFAULT_CURRENCY, get_experience_level
from data_loader import get_profile
from skill_engine import score_skill


# ── Static tables ─────────────────────────────────────────────────────────────
_FX: dict[str, float] = {
    "USD": 1.00, "INR": 83.50, "EUR": 0.92,
    "GBP": 0.79, "AED": 3.67, "SGD": 1.35,
}

_CITY_MULT: dict[str, float] = {
    "bangalore": 1.20, "bengaluru": 1.20, "mumbai": 1.15,
    "delhi": 1.10, "ncr": 1.10, "hyderabad": 1.08,
    "pune": 1.05, "chennai": 1.05, "india": 1.00,
    "san francisco": 1.30, "new york": 1.25, "seattle": 1.20,
    "austin": 1.05, "united states": 1.00, "remote": 1.00,
}

_PREMIUM_THRESHOLD   = 85
_PREMIUM_MULTIPLIER  = 1.08


# ── Result model ──────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class SalaryRange:
    role:             str
    level:            str
    location:         str
    currency:         str
    salary_min:       int
    salary_median:    int
    salary_max:       int
    confidence:       float
    confidence_label: str
    skill_premium:    bool
    notes:            str


# ── Helpers ───────────────────────────────────────────────────────────────────
def _city_mult(location: str) -> float:
    loc = location.strip().lower()
    for city, m in _CITY_MULT.items():
        if city in loc:
            return m
    return 1.00


def _has_premium(skills: list[str]) -> bool:
    return sum(1 for s in skills if score_skill(s) >= _PREMIUM_THRESHOLD) >= 3


def _convert(amount: int, from_cur: str, to_cur: str) -> int:
    if from_cur == to_cur:
        return amount
    usd = amount / _FX.get(from_cur, 1.0)
    return int(round(usd * _FX.get(to_cur, 1.0), -2))


def _label(score: float) -> str:
    return "High" if score >= 0.80 else "Medium" if score >= 0.60 else "Low"


# ── Public API ────────────────────────────────────────────────────────────────
def get_salary(
    role:     str,
    years:    int,
    location: str       = "India",
    currency: str       = DEFAULT_CURRENCY,
    skills:   list[str] | None = None,
) -> SalaryRange:
    level   = get_experience_level(years)
    profile = get_profile(role, level, location) or get_profile(role, level, "India")

    if profile:
        lo, med, hi   = profile["salary_min"], profile["salary_median"], profile["salary_max"]
        base_cur      = profile.get("currency", "INR")
        confidence    = 0.85
    else:
        lo, med, hi   = 500_000, 800_000, 1_200_000
        base_cur      = "INR"
        confidence    = 0.40

    # city adjustment
    mult = _city_mult(location)
    lo, med, hi = int(lo * mult), int(med * mult), int(hi * mult)

    # skill premium
    premium = bool(skills and _has_premium(skills))
    if premium:
        lo, med, hi = int(lo * _PREMIUM_MULTIPLIER), int(med * _PREMIUM_MULTIPLIER), int(hi * _PREMIUM_MULTIPLIER)
        confidence  = min(confidence + 0.05, 0.95)

    # currency conversion
    if currency != base_cur:
        lo  = _convert(lo,  base_cur, currency)
        med = _convert(med, base_cur, currency)
        hi  = _convert(hi,  base_cur, currency)

    notes = f"{level} {role} in {location}"
    if mult != 1.0:
        notes += f" · city {mult}x"
    if premium:
        notes += " · skill premium +8%"

    return SalaryRange(
        role=role, level=level, location=location, currency=currency,
        salary_min=lo, salary_median=med, salary_max=hi,
        confidence=round(confidence, 2), confidence_label=_label(confidence),
        skill_premium=premium, notes=notes,
    )


def fmt_salary(s: SalaryRange) -> str:
    sym = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£"}.get(s.currency, "")
    def f(n: int) -> str:
        if s.currency == "INR" and n >= 100_000:
            return f"{n/100_000:.1f}L"
        return f"{n/1000:.0f}K" if n >= 1000 else str(n)
    return f"{sym}{f(s.salary_min)} – {sym}{f(s.salary_median)} – {sym}{f(s.salary_max)}  [{s.confidence_label} {s.confidence:.0%}]"