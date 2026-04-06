"""
schemas.py — Pydantic v2 request / response models.
"""

from __future__ import annotations
from pydantic import BaseModel, Field, field_validator
from typing import Optional, Union
from config import SUPPORTED_CURRENCIES


class JDRequest(BaseModel):
    role:             str             = Field(...,     min_length=2, max_length=100, examples=["ML Engineer"])
    experience_years: Union[int, str] = Field("0-1",  examples=["0-1", "2-5", "5+", 3])
    location:         str             = Field("India", max_length=100, examples=["India", "Bangalore"])
    currency:         str             = Field("INR",   max_length=3,   examples=["INR", "USD"])
    context:          Optional[str]   = Field(None,    max_length=500)
    use_llm:          bool            = Field(True)

    @field_validator("role")
    @classmethod
    def strip_role(cls, v: str) -> str:
        return v.strip()

    @field_validator("experience_years", mode="before")
    @classmethod
    def default_experience(cls, v):
        if v is None or (isinstance(v, str) and v.strip() == ""):
            return "0-1"
        if isinstance(v, int):
            if not (0 <= v <= 40):
                raise ValueError("experience_years must be 0–40")
            return v
        s = str(v).strip()
        return s if s else "0-1"

    @field_validator("location", mode="before")
    @classmethod
    def default_location(cls, v):
        if v is None or str(v).strip() == "":
            return "India"
        return str(v).strip()

    @field_validator("currency", mode="before")
    @classmethod
    def validate_currency(cls, v):
        if v is None or str(v).strip() == "":
            return "INR"
        cur = str(v).strip().upper()
        if cur not in SUPPORTED_CURRENCIES:
            raise ValueError(f"Unsupported currency '{cur}'. Supported: {SUPPORTED_CURRENCIES}")
        return cur


class HealthResponse(BaseModel):
    status:       str
    roles_loaded: int
    llm_enabled:  bool