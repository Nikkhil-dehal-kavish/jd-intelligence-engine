"""
data_loader.py — loads skills_final.json once at startup.
Provides O(1) profile lookup via an in-memory index.
"""

from __future__ import annotations
import json
from functools import lru_cache
from typing import Optional

from config import SKILLS_DATA_PATH


@lru_cache(maxsize=1)
def _profiles() -> list[dict]:
    with open(SKILLS_DATA_PATH, encoding="utf-8") as f:
        return json.load(f)["profiles"]


@lru_cache(maxsize=1)
def _index() -> dict[tuple, dict]:
    """(role, level, location) → profile  — all lowercased keys."""
    return {
        (p["role"].lower(), p["experience_level"].lower(), p["location"].lower()): p
        for p in _profiles()
    }


def get_profile(role: str, level: str, location: str = "India") -> Optional[dict]:
    """Exact match → India fallback → None."""
    idx = _index()
    key = (role.lower(), level.lower(), location.lower())
    return idx.get(key) or idx.get((role.lower(), level.lower(), "india"))


def available_roles() -> list[str]:
    return sorted({p["role"] for p in _profiles()})


def available_locations() -> list[str]:
    return sorted({p["location"] for p in _profiles()})