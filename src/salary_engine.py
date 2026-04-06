"""
salary_engine.py — optimized with async LLM path

Fixes Applied:
  1. _get_salary_data — LLM salary properly parsed and used when dataset has no match
  2. _fallback_data — returns proper dict structure matching "found=True" path
     so _build_salary_range always gets same keys regardless of source
  3. _build_salary_range — defensive .get() on all data keys, never KeyErrors
  4. Salary response format is IDENTICAL for dataset roles and LLM-generated roles
"""

from __future__ import annotations
from dataclasses import dataclass
from config import (
    DEFAULT_CURRENCY, parse_experience, OPENAI_API_KEY,
    SALARY_BOUNDS, SALARY_FALLBACK,
)
from data_loader import get_profile
from skill_engine import score_skill, llm_estimate_salary_async


_CITY_MULT: dict[str, float] = {
    "bangalore": 1.20, "bengaluru": 1.20, "mumbai": 1.15,
    "delhi": 1.10, "ncr": 1.10, "hyderabad": 1.08,
    "pune": 1.05, "chennai": 1.05, "india": 1.00,
    "san francisco": 1.30, "new york": 1.25, "seattle": 1.20,
    "austin": 1.05, "united states": 1.00, "remote": 1.00,
}

_FX: dict[str, float] = {
    "USD": 1.00, "INR": 83.50, "EUR": 0.92,
    "GBP": 0.79, "AED": 3.67, "SGD": 1.35,
}

_PREMIUM_THRESHOLD  = 85
_PREMIUM_MULTIPLIER = 1.08

_EXP_MAP = {
    "Junior": ("0–2 years", 0, 2),
    "Mid":    ("2–5 years", 2, 5),
    "Senior": ("5+ years",  5, 20),
}


def _parse_raw_years(raw) -> tuple[str, int, int] | None:
    """
    Parse raw experience_years into exact (label, min, max).
    "3-5" -> ("3\u20135 years", 3, 5)
    "5-8" -> ("5\u20138 years", 5, 8)  
    "10+" -> ("10+ years", 10, 30)
    Falls back to None if unparseable.
    """
    import re
    s = str(raw).strip()
    m = re.match(r"^(\d+)\s*[-\u2013]\s*(\d+)$", s)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        return (f"{lo}\u2013{hi} years", lo, hi)
    m = re.match(r"^(\d+)\+$", s)
    if m:
        lo = int(m.group(1))
        return (f"{lo}+ years", lo, lo + 20)
    m = re.match(r"^(\d+)$", s)
    if m:
        n = int(m.group(1))
        return (f"{n} years", n, n)
    return None



@dataclass(frozen=True)
class SalaryRange:
    role:             str
    level:            str
    location:         str
    currency:         str
    salary_min:       int
    salary_median:    int
    salary_max:       int
    salary_inr:       dict
    salary_usd:       dict
    experience_label: str
    experience_min:   int
    experience_max:   int
    confidence:       float
    confidence_label: str
    skill_premium:    bool
    notes:            str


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
    return int(round(amount / _FX.get(from_cur, 1.0) * _FX.get(to_cur, 1.0), -2))


def _label(score: float) -> str:
    return "High" if score >= 0.80 else "Medium" if score >= 0.60 else "Low"


def _clamp_salary(lo: int, med: int, hi: int, level: str, currency: str) -> tuple[int, int, int]:
    bounds = SALARY_BOUNDS.get(level, SALARY_BOUNDS["Mid"])
    if currency == "USD":
        mn, mx = bounds[2], bounds[3]
    else:
        mn = _convert(bounds[0], "INR", currency)
        mx = _convert(bounds[1], "INR", currency)
    lo  = max(mn, min(lo,  mx))
    med = max(mn, min(med, mx))
    hi  = max(mn, min(hi,  mx))
    lo  = min(lo, med)
    hi  = max(hi, med)
    return lo, med, hi


def _apply_mult(val: int, mult: float) -> int:
    return int(val * mult)


def _to_inr_usd(lo: int, med: int, hi: int, from_cur: str) -> tuple[dict, dict]:
    return (
        {
            "min":    _convert(lo,  from_cur, "INR"),
            "median": _convert(med, from_cur, "INR"),
            "max":    _convert(hi,  from_cur, "INR"),
        },
        {
            "min":    _convert(lo,  from_cur, "USD"),
            "median": _convert(med, from_cur, "USD"),
            "max":    _convert(hi,  from_cur, "USD"),
        },
    )


def _exp_info(level: str, raw_years=None) -> tuple[str, int, int]:
    """
    Returns (label, min, max).
    raw_years provided → parse exact input ("3-5" → "3–5 years").
    Falls back to level-based map when raw parse fails.
    """
    if raw_years is not None:
        parsed = _parse_raw_years(raw_years)
        if parsed:
            return parsed
    return _EXP_MAP.get(level, ("2–5 years", 2, 5))


def _fallback_data(level: str, raw_years=None) -> dict:
    """
    Static fallback when no dataset AND no LLM available.

    FIX: Returns same keys as "found=True" path so _build_salary_range
    never gets a KeyError regardless of which path produced the data.
    Uses SALARY_FALLBACK from config as the base numbers.
    """
    exp_label, exp_min, exp_max = _exp_info(level, raw_years)
    lo  = SALARY_FALLBACK.get("lo",  300_000)
    med = SALARY_FALLBACK.get("med", 500_000)
    hi  = SALARY_FALLBACK.get("hi",  800_000)
    return {
        "found":      False,           # marks as fallback for warnings
        "lo":         lo,
        "med":        med,
        "hi":         hi,
        "work_cur":   "INR",
        "confidence": 0.50,
        "mult":       1.0,
        "exp_label":  exp_label,
        "exp_min":    exp_min,
        "exp_max":    exp_max,
    }


# ── Data fetching ─────────────────────────────────────────────────────────────
def _get_profile_data(role: str, level: str, location: str, currency: str, raw_years=None) -> dict:
    """
    Try to get salary from dataset profile.
    Returns dict with found=True/False and consistent keys always.
    """
    profile = get_profile(role, level, location) or get_profile(role, level, "India")
    exp_label, exp_min, exp_max = _exp_info(level, raw_years)

    if not profile:
        return {
            "found":     False,
            "exp_label": exp_label,
            "exp_min":   exp_min,
            "exp_max":   exp_max,
        }

    base_inr = profile.get("salary_inr", {})
    base_usd = profile.get("salary_usd", {})

    if currency == "USD" and base_usd:
        lo, med, hi = base_usd["min"], base_usd["median"], base_usd["max"]
        work_cur = "USD"
    else:
        lo  = base_inr.get("min",    profile.get("salary_min",    0))
        med = base_inr.get("median", profile.get("salary_median", 0))
        hi  = base_inr.get("max",    profile.get("salary_max",    0))
        work_cur = "INR"

    mult = _city_mult(location)
    return {
        "found":      True,
        "lo":         _apply_mult(lo,  mult),
        "med":        _apply_mult(med, mult),
        "hi":         _apply_mult(hi,  mult),
        "work_cur":   work_cur,
        "confidence": 0.85,
        "mult":       mult,
        "exp_label":  profile.get("experience_years_label", exp_label),
        "exp_min":    profile.get("experience_years_min",   exp_min),
        "exp_max":    profile.get("experience_years_max",   exp_max),
    }


def _get_salary_data_sync(role: str, level: str, location: str,
                           currency: str, skills: list, raw_years=None) -> dict:
    """Sync path — dataset only, no LLM."""
    d = _get_profile_data(role, level, location, currency, raw_years)
    if d["found"]:
        return d
    return _fallback_data(level, raw_years)


async def _get_salary_data(role: str, level: str, location: str,
                            currency: str, skills: list, raw_years=None) -> dict:
    """
    Async path — dataset first, LLM estimation if no dataset match.

    FIX: LLM salary response is now fully parsed into the standard dict
    structure so _build_salary_range receives identical keys in all cases.
    """
    # ── Try dataset first
    d = _get_profile_data(role, level, location, currency)
    if d["found"]:
        return d

    # ── Dataset miss → try LLM salary estimation
    exp_label, exp_min, exp_max = _exp_info(level)

    if not OPENAI_API_KEY:
        return _fallback_data(level, raw_years)

    llm_sal = await llm_estimate_salary_async(role, level, location, skills)

    if llm_sal and llm_sal.get("min", 0) > 0:
        work_cur = llm_sal.get("currency", "INR")
        lo  = int(llm_sal["min"])
        med = int(llm_sal["median"])
        hi  = int(llm_sal["max"])

        # Clamp to reasonable bounds — LLM can sometimes hallucinate wild numbers
        lo, med, hi = _clamp_salary(lo, med, hi, level, work_cur)

        return {
            "found":      True,            # LLM gave us real numbers
            "lo":         lo,
            "med":        med,
            "hi":         hi,
            "work_cur":   work_cur,
            "confidence": min(float(llm_sal.get("confidence", 0.70)), 0.80),
            "mult":       1.0,             # city mult already factored in by LLM
            "exp_label":  exp_label,
            "exp_min":    exp_min,
            "exp_max":    exp_max,
        }

    # ── Both dataset and LLM failed → static fallback
    return _fallback_data(level, raw_years)


def _build_salary_range(role: str, level: str, location: str,
                         currency: str, data: dict, skills: list) -> SalaryRange:
    """
    Build SalaryRange from salary data dict.

    FIX: Uses .get() with safe defaults on all keys so this never raises
    a KeyError regardless of whether data came from dataset, LLM, or fallback.
    """
    lo       = data.get("lo",         0)
    med      = data.get("med",        0)
    hi       = data.get("hi",         0)
    work_cur = data.get("work_cur",   "INR")
    confidence = data.get("confidence", 0.50)

    # Apply skill premium if high-demand skills detected
    premium = _has_premium(skills)
    if premium:
        lo  = _apply_mult(lo,  _PREMIUM_MULTIPLIER)
        med = _apply_mult(med, _PREMIUM_MULTIPLIER)
        hi  = _apply_mult(hi,  _PREMIUM_MULTIPLIER)
        confidence = min(confidence + 0.05, 0.95)

    # Convert to requested output currency
    if currency != work_cur:
        lo  = _convert(lo,  work_cur, currency)
        med = _convert(med, work_cur, currency)
        hi  = _convert(hi,  work_cur, currency)
        final_cur = currency
    else:
        final_cur = work_cur

    out_inr, out_usd = _to_inr_usd(lo, med, hi, final_cur)

    mult  = data.get("mult", 1.0)
    notes = f"{level} {role} in {location}"
    if mult and mult != 1.0:
        notes += f" · city {mult}x"
    if premium:
        notes += " · skill premium +8%"
    if not data.get("found"):
        notes += " · estimated (role not in dataset)"

    return SalaryRange(
        role=role, level=level, location=location, currency=currency,
        salary_min=lo, salary_median=med, salary_max=hi,
        salary_inr=out_inr, salary_usd=out_usd,
        experience_label=data.get("exp_label", "2–5 years"),
        experience_min=data.get("exp_min",   2),
        experience_max=data.get("exp_max",   5),
        confidence=round(confidence, 2),
        confidence_label=_label(confidence),
        skill_premium=premium,
        notes=notes,
    )


# ── Public async API ──────────────────────────────────────────────────────────
async def get_salary_async(
    role:     str,
    years,
    location: str       = "India",
    currency: str       = DEFAULT_CURRENCY,
    skills:   list[str] | None = None,
) -> SalaryRange:
    level, _ = parse_experience(years)
    data     = await _get_salary_data(role, level, location, currency, list(skills or []), raw_years=years)
    return _build_salary_range(role, level, location, currency, data, list(skills or []))


def get_salary(role: str, years, location: str = "India",
               currency: str = DEFAULT_CURRENCY,
               skills: list[str] | None = None) -> SalaryRange:
    level, _ = parse_experience(years)
    data     = _get_salary_data_sync(role, level, location, currency, list(skills or []), raw_years=years)
    return _build_salary_range(role, level, location, currency, data, list(skills or []))


def fmt_salary(s: SalaryRange) -> str:
    sym = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£"}.get(s.currency, "")
    def f(n: int) -> str:
        if s.currency == "INR" and n >= 100_000:
            return f"{n/100_000:.1f}L"
        return f"{n/1000:.0f}K" if n >= 1000 else str(n)
    return (
        f"{sym}{f(s.salary_min)} – {sym}{f(s.salary_median)} – {sym}{f(s.salary_max)}"
        f"  [{s.confidence_label} {s.confidence:.0%}]"
    )