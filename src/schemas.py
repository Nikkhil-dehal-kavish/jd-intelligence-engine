"""
schemas.py — Pydantic v2 request / response models.
Single source of truth for API contract.
"""

from __future__ import annotations
from pydantic import BaseModel, Field, field_validator
from typing import Optional


# ── Request ───────────────────────────────────────────────────────────────────
class JDRequest(BaseModel):
    role:             str            = Field(..., min_length=2, max_length=100, examples=["DevOps Engineer"])
    experience_years: int            = Field(..., ge=0, le=40,                 examples=[4])
    location:         str            = Field("India", max_length=100,          examples=["Bangalore"])
    currency:         str            = Field("INR",   max_length=3,            examples=["INR"])
    context:          Optional[str]  = Field(None,    max_length=500)
    use_llm:          bool           = Field(True)
    tone:             str            = Field("professional", max_length=50)

    @field_validator("role")
    @classmethod
    def strip_role(cls, v: str) -> str:
        return v.strip()

    @field_validator("currency")
    @classmethod
    def upper_currency(cls, v: str) -> str:
        return v.upper()


# ── Sub-models ────────────────────────────────────────────────────────────────
class SkillSet(BaseModel):
    core:         list[str]
    tools:        list[str]
    soft:         list[str]
    emerging:     list[str]
    top_demanded: list[dict]
    llm_refined:  bool


class SalaryInfo(BaseModel):
    min:              int
    median:           int
    max:              int
    currency:         str
    confidence:       float
    confidence_label: str
    skill_premium:    bool
    formatted:        str
    notes:            str


class JDContent(BaseModel):
    summary:          str
    responsibilities: list[str]
    requirements:     list[str]
    nice_to_have:     list[str]
    word_count:       int
    confidence_score: float
    confidence_label: str
    used_llm:         bool
    warnings:         list[str]


# ── Response ──────────────────────────────────────────────────────────────────
class JDResponse(BaseModel):
    role:        str
    level:       str
    location:    str
    skills:      SkillSet
    salary:      SalaryInfo
    jd:          JDContent
    duration_ms: int
    warnings:    list[str]


class HealthResponse(BaseModel):
    status:      str
    roles_loaded: int
    llm_enabled: bool