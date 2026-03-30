"""
salary_engine.py — optimized with async LLM path
"""

from __future__ import annotations
from dataclasses import dataclass
from config import DEFAULT_CURRENCY, parse_experience, OPENAI_API_KEY, SALARY_BOUNDS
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
    """Clamp LLM-generated salary within configured bounds."""
    bounds = SALARY_BOUNDS.get(level, SALARY_BOUNDS["Mid"])
    if currency == "USD":
        mn, mx = bounds[2], bounds[3]
    else:
        # For all non-USD, convert INR bounds
        mn = _convert(bounds[0], "INR", currency)
        mx = _convert(bounds[1], "INR", currency)
    lo  = max(mn, min(lo,  mx))
    med = max(mn, min(med, mx))
    hi  = max(mn, min(hi,  mx))
    # Ensure order: lo <= med <= hi
    lo  = min(lo, med)
    hi  = max(hi, med)
    return lo, med, hi


def _apply_mult(val: int, mult: float) -> int:
    return int(val * mult)


def _to_inr_usd(lo: int, med: int, hi: int, from_cur: str) -> tuple[dict, dict]:
    return (
        {"min": _convert(lo, from_cur, "INR"), "median": _convert(med, from_cur, "INR"), "max": _convert(hi, from_cur, "INR")},
        {"min": _convert(lo, from_cur, "USD"), "median": _convert(med, from_cur, "USD"), "max": _convert(hi, from_cur, "USD")},
    )


# ── Data fetching (pure I/O, no computation) ──────────────────────────────────
def _get_profile_data(role: str, level: str, location: str, currency: str) -> dict:
    """Fetch raw salary numbers from dataset. Returns dict with lo/med/hi/work_cur/confidence/etc."""
    profile    = get_profile(role, level, location) or get_profile(role, level, "India")
    exp_label, exp_min, exp_max = _EXP_MAP.get(level, ("2–5 years", 2, 5))

    if not profile:
        return {"found": False, "exp_label": exp_label, "exp_min": exp_min, "exp_max": exp_max}

    base_inr = profile.get("salary_inr", {})
    base_usd = profile.get("salary_usd", {})

    if currency == "USD" and base_usd:
        lo, med, hi = base_usd["min"], base_usd["median"], base_usd["max"]
        work_cur = "USD"
    else:
        lo  = base_inr.get("min",    profile["salary_min"])
        med = base_inr.get("median", profile["salary_median"])
        hi  = base_inr.get("max",    profile["salary_max"])
        work_cur = "INR"

    mult = _city_mult(location)
    return {
        "found": True,
        "lo": _apply_mult(lo, mult), "med": _apply_mult(med, mult), "hi": _apply_mult(hi, mult),
        "work_cur": work_cur, "confidence": 0.85, "mult": mult,
        "exp_label": profile.get("experience_years_label", exp_label),
        "exp_min":   profile.get("experience_years_min",   exp_min),
        "exp_max":   profile.get("experience_years_max",   exp_max),
    }


def _get_salary_data_sync(role: str, level: str, location: str,
                           currency: str, skills: list) -> dict:
    d = _get_profile_data(role, level, location, currency)
    if d["found"]:
        return d
    return {"found": False, "lo": 500_000, "med": 800_000, "hi": 1_200_000,
            "work_cur": "INR", "confidence": 0.40, "mult": 1.0,
            **{k: d[k] for k in ("exp_label", "exp_min", "exp_max")}}


async def _get_salary_data(role: str, level: str, location: str,
                            currency: str, skills: list) -> dict:
    d = _get_profile_data(role, level, location, currency)
    if d["found"]:
        return d

    # Unknown role — async LLM estimation
    llm_sal = await llm_estimate_salary_async(role, level, location, skills) if OPENAI_API_KEY else None
    exp_label, exp_min, exp_max = _EXP_MAP.get(level, ("2–5 years", 2, 5))

    if llm_sal and llm_sal.get("min", 0) > 0:
        work_cur = llm_sal.get("currency", "INR")
        lo  = int(llm_sal["min"])
        med = int(llm_sal["median"])
        hi  = int(llm_sal["max"])
        # Clamp to configured bounds — prevent runaway LLM values
        lo, med, hi = _clamp_salary(lo, med, hi, level, work_cur)
        return {
            "found": True,
            "lo": lo, "med": med, "hi": hi,
            "work_cur": work_cur,
            "confidence": min(float(llm_sal.get("confidence", 0.70)), 0.80),
            "mult": 1.0,
            "exp_label": exp_label, "exp_min": exp_min, "exp_max": exp_max,
        }
    return {"found": False, "lo": 500_000, "med": 800_000, "hi": 1_200_000,
            "work_cur": "INR", "confidence": 0.40, "mult": 1.0,
            "exp_label": exp_label, "exp_min": exp_min, "exp_max": exp_max}


def _build_salary_range(role: str, level: str, location: str,
                         currency: str, data: dict, skills: list) -> SalaryRange:
    lo, med, hi  = data["lo"], data["med"], data["hi"]
    work_cur     = data["work_cur"]
    confidence   = data["confidence"]

    premium = _has_premium(skills)
    if premium:
        lo  = _apply_mult(lo,  _PREMIUM_MULTIPLIER)
        med = _apply_mult(med, _PREMIUM_MULTIPLIER)
        hi  = _apply_mult(hi,  _PREMIUM_MULTIPLIER)
        confidence = min(confidence + 0.05, 0.95)

    if currency != work_cur:
        lo, med, hi = _convert(lo, work_cur, currency), _convert(med, work_cur, currency), _convert(hi, work_cur, currency)
        final_cur = currency
    else:
        final_cur = work_cur

    out_inr, out_usd = _to_inr_usd(lo, med, hi, final_cur)

    mult  = data.get("mult", 1.0)
    notes = f"{level} {role} in {location}"
    if mult != 1.0:
        notes += f" · city {mult}x"
    if premium:
        notes += " · skill premium +8%"

    return SalaryRange(
        role=role, level=level, location=location, currency=currency,
        salary_min=lo, salary_median=med, salary_max=hi,
        salary_inr=out_inr, salary_usd=out_usd,
        experience_label=data["exp_label"], experience_min=data["exp_min"], experience_max=data["exp_max"],
        confidence=round(confidence, 2), confidence_label=_label(confidence),
        skill_premium=premium, notes=notes,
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
    data     = await _get_salary_data(role, level, location, currency, list(skills or []))
    return _build_salary_range(role, level, location, currency, data, list(skills or []))


# Sync fallback
def get_salary(role: str, years, location: str = "India",
               currency: str = DEFAULT_CURRENCY,
               skills: list[str] | None = None) -> SalaryRange:
    level, _ = parse_experience(years)
    data     = _get_salary_data_sync(role, level, location, currency, list(skills or []))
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