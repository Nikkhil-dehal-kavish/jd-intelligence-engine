"""
config.py — central config, loaded once at startup.
"""

from __future__ import annotations
import os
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

# ── Experience bands ──────────────────────────────────────────────────────────
# Accepted range strings → (level, representative_years)
EXPERIENCE_RANGES: dict[str, tuple[str, int]] = {
    "0-2":  ("Junior", 1),
    "0-1":  ("Junior", 1),
    "1-2":  ("Junior", 1),
    "2-5":  ("Mid",    3),
    "3-5":  ("Mid",    3),
    "2-4":  ("Mid",    3),
    "5+":   ("Senior", 7),
    "5-10": ("Senior", 7),
    "7+":   ("Senior", 8),
}

EXPERIENCE_BANDS: dict[str, tuple[int, int]] = {
    "Junior": (0, 2),
    "Mid":    (2, 5),
    "Senior": (5, 99),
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
    """
    Accepts:
      - int   : 3        → ("Mid", 3)
      - range : "2-5"    → ("Mid", 3)
      - str   : "5+"     → ("Senior", 7)

    Returns (level, representative_years)
    """
    if isinstance(value, int):
        return get_experience_level(value), value

    v = str(value).strip().lower().replace(" ", "")

    # direct range lookup
    if v in EXPERIENCE_RANGES:
        return EXPERIENCE_RANGES[v]

    # parse "X-Y" → midpoint
    if "-" in v:
        parts = v.split("-")
        try:
            lo, hi = int(parts[0]), int(parts[1])
            mid = (lo + hi) // 2
            return get_experience_level(mid), mid
        except ValueError:
            pass

    # parse "X+" → X
    if v.endswith("+"):
        try:
            yr = int(v[:-1])
            return get_experience_level(yr), yr
        except ValueError:
            pass

    # fallback: try parse as plain int string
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

# ── Salary bounds (LLM salary clamped within these) ──────────────────────────
# Format: level → (min_inr, max_inr, min_usd, max_usd)
# LLM-generated salaries outside these bounds get clamped
SALARY_BOUNDS: dict[str, tuple[int, int, int, int]] = {
    "Junior": (200_000,  1_500_000,   3_000,   60_000),
    "Mid":    (500_000,  5_000_000,   8_000,  180_000),
    "Senior": (1_000_000, 15_000_000, 15_000,  400_000),
}