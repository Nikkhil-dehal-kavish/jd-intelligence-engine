"""
config.py — central config, loaded once at startup.
"""

from __future__ import annotations
import os
import re
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR         = Path(__file__).parent.parent
DATA_DIR         = ROOT_DIR / "data"
SKILLS_DATA_PATH = DATA_DIR / "skills_final.json"

# ── OpenAI LLM ────────────────────────────────────────────────────────────────
OPENAI_API_KEY  = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL       = "gpt-4o-mini"
LLM_MAX_TOKENS  = 2048
LLM_TEMPERATURE = 0.3

# ── Quality gate ──────────────────────────────────────────────────────────────
MIN_JD_WORDS   = 150
MIN_CONFIDENCE = 0.60
MAX_LLM_RETRIES = 2

# ── Salary ────────────────────────────────────────────────────────────────────
DEFAULT_CURRENCY     = "INR"
SUPPORTED_CURRENCIES = ["INR", "USD", "EUR", "GBP", "AED", "SGD"]

# ── Salary fallback defaults (when no dataset + no LLM) ──────────────────────
SALARY_FALLBACK = {"lo": 500_000, "med": 800_000, "hi": 1_200_000,
                   "work_cur": "INR", "confidence": 0.40, "mult": 1.0}

# ── Experience bands ──────────────────────────────────────────────────────────
EXPERIENCE_RANGES: dict[str, tuple[str, int]] = {
    "0-1":  ("Junior", 1),
    "0-2":  ("Junior", 1),
    "1-2":  ("Junior", 1),
    "1-3":  ("Junior", 1),
    "2-4":  ("Mid",    3),
    "2-5":  ("Mid",    3),
    "3-5":  ("Mid",    3),
    "4-5":  ("Mid",    4),
    "3-6":  ("Mid",    4),
    "4-6":  ("Mid",    4),
    "4-7":  ("Mid",    5),
    "5+":   ("Senior", 7),
    "5-10": ("Senior", 7),
    "6+":   ("Senior", 7),
    "7+":   ("Senior", 8),
    "8+":   ("Senior", 9),
    "10+":  ("Senior", 12),
}

EXPERIENCE_BANDS: dict[str, tuple[int, int]] = {
    "Junior": (0, 2),
    "Mid":    (2, 5),
    "Senior": (5, 99),
}

EXP_LEVEL_LABELS: dict[str, str] = {
    "Junior": "0–2 years",
    "Mid":    "2–5 years",
    "Senior": "5+ years",
}

SUPPORTED_ROLES = [
    "Full Stack Developer",
    "Frontend Developer",
    "Backend Developer",
    "Data Scientist",
    "Machine Learning Engineer",
    "DevOps Engineer",
    "Data Analyst",
    "Mobile App Developer",
    "Software Engineer",
    "Project Manager",
]


def parse_experience(value: str | int) -> tuple[str, int]:
    if isinstance(value, int):
        return get_experience_level(value), value

    v = str(value).strip().lower()

    if v in ("fresher", "entry", "entry level", "junior", "0-1", "trainee"):
        return "Junior", 1
    if v in ("mid", "middle", "mid-level", "intermediate"):
        return "Mid", 3
    if v in ("senior", "sr", "lead", "principal", "staff", "expert", "experienced"):
        return "Senior", 7

    v = re.sub(r"\s*(years?|yrs?)\s*$", "", v).strip().replace(" ", "")

    if v in EXPERIENCE_RANGES:
        return EXPERIENCE_RANGES[v]

    if "-" in v:
        parts = v.split("-")
        try:
            lo, hi = int(parts[0]), int(parts[1])
            return get_experience_level(lo), (lo + hi) // 2
        except (ValueError, IndexError):
            pass

    if v.endswith("+"):
        try:
            yr = int(v[:-1])
            return get_experience_level(yr), yr
        except ValueError:
            pass

    try:
        yr = int(v)
        return get_experience_level(yr), yr
    except ValueError:
        return "Mid", 3


def get_experience_level(years: int) -> str:
    for level, (lo, hi) in EXPERIENCE_BANDS.items():
        if lo <= years < hi:
            return level
    return "Senior"


def sanitize_context(ctx: str | None, max_len: int = 500) -> str | None:
    """Strip prompt-injection patterns from user-provided context."""
    if not ctx:
        return None
    # Remove common injection patterns
    cleaned = re.sub(
        r"(ignore\s+(all\s+)?(previous|above|prior)\s+(instructions?|rules?|prompts?))",
        "", ctx, flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"(you\s+are\s+now|act\s+as|pretend\s+to\s+be|system\s*:)",
        "", cleaned, flags=re.IGNORECASE,
    )
    return cleaned.strip()[:max_len] or None


# ── Salary bounds (LLM salary clamped within these) ──────────────────────────
SALARY_BOUNDS: dict[str, tuple[int, int, int, int]] = {
    "Junior": (200_000,  1_500_000,   3_000,   60_000),
    "Mid":    (500_000,  5_000_000,   8_000,  180_000),
    "Senior": (1_000_000, 15_000_000, 15_000,  400_000),
}