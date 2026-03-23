"""
config.py — central config, loaded once at startup.
All values overridable via environment variables.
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
MIN_JD_WORDS      = 150
MIN_CONFIDENCE    = 0.60
MAX_LLM_RETRIES   = 2

# ── Salary ────────────────────────────────────────────────────────────────────
DEFAULT_CURRENCY  = "INR"
SUPPORTED_CURRENCIES = ["INR", "USD", "EUR", "GBP", "AED", "SGD"]

# ── Experience bands ─────────────────────────────────────────────────────────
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


def get_experience_level(years: int) -> str:
    for level, (lo, hi) in EXPERIENCE_BANDS.items():
        if lo <= years < hi:
            return level
    return "Senior"