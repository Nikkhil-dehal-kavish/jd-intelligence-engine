"""
api/routes.py — optimized with parallel async calls
POST /api/generate  → skills + salary (parallel)
GET  /api/health
GET  /api/roles
"""

from __future__ import annotations
import time
import asyncio
from fastapi import APIRouter
from schemas       import JDRequest, HealthResponse
from skill_engine  import get_skills_async, normalize_role, parse_experience, skills_for_level
from salary_engine import get_salary_async, fmt_salary
from data_loader   import available_roles
from config        import OPENAI_API_KEY

router = APIRouter(prefix="/api")


@router.post("/generate")
async def generate(req: JDRequest) -> dict:
    t0       = time.perf_counter()
    warnings: list[str] = []

    # ── Fast path: resolve role + level first (no I/O) ───────────────────────
    role      = normalize_role(req.role)
    level_str, rep_years = parse_experience(req.experience_years)
    base      = skills_for_level(role, rep_years, req.location)
    in_dataset = bool(base["core"] or base["tools"])

    if req.use_llm and OPENAI_API_KEY:
        # ── Parallel: skills LLM + salary (fire both at once) ────────────────
        from skill_engine  import _llm_refine_async, _llm_generate_async
        from salary_engine import _get_salary_data

        sal_data_task = asyncio.create_task(
            _get_salary_data(role, level_str, req.location, req.currency, base["core"] + base["tools"])
        )

        if in_dataset:
            skills_task = asyncio.create_task(
                _llm_refine_async(role, req.experience_years, req.location, base, req.context)
            )
        else:
            skills_task = asyncio.create_task(
                _llm_generate_async(role, level_str, req.experience_years, req.location, req.context)
            )

        refined, sal_data = await asyncio.gather(skills_task, sal_data_task)
    else:
        # ── No LLM: both sync (fast, no API calls) ───────────────────────────
        from salary_engine import _get_salary_data_sync
        refined  = {**base, "llm_refined": False, "llm_generated": False}
        sal_data = _get_salary_data_sync(role, level_str, req.location, req.currency,
                                          base["core"] + base["tools"])

    if not refined.get("llm_refined"):
        warnings.append("skills: dataset-only (LLM not applied)")

    from salary_engine import _build_salary_range, fmt_salary
    salary = _build_salary_range(role, level_str, req.location, req.currency, sal_data,
                                  refined["core"] + refined["tools"] + refined["emerging"])

    from skill_engine import rank_skills
    all_s = refined["core"] + refined["tools"] + refined["emerging"]

    return {
        "role":             role,
        "level":            refined.get("level", level_str),
        "experience_range": salary.experience_label,
        "location":         req.location,
        "currency":         req.currency,
        "skills": {
            "core":          refined["core"],
            "tools":         refined["tools"],
            "soft":          refined["soft"],
            "emerging":      refined["emerging"],
            "top_demanded":  rank_skills(all_s),
            "llm_refined":   refined.get("llm_refined", False),
            "llm_generated": refined.get("llm_generated", False),
            "in_dataset":    in_dataset,
        },
        "salary": {
            "inr":              salary.salary_inr,
            "usd":              salary.salary_usd,
            "formatted":        fmt_salary(salary),
            "confidence":       salary.confidence,
            "confidence_label": salary.confidence_label,
            "skill_premium":    salary.skill_premium,
            "notes":            salary.notes,
        },
        "duration_ms": int((time.perf_counter() - t0) * 1000),
        "warnings":    warnings,
    }


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status       = "ok",
        roles_loaded = len(available_roles()),
        llm_enabled  = bool(OPENAI_API_KEY),
    )


@router.get("/roles")
async def roles() -> dict:
    return {"roles": available_roles()}