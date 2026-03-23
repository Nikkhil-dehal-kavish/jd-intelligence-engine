"""
api/routes.py — REST endpoints.

POST /api/generate   → full JD + skills + salary
GET  /api/health     → liveness check
GET  /api/roles      → supported roles list
"""

from __future__ import annotations
import time

from fastapi import APIRouter, HTTPException

from schemas import JDRequest, JDResponse, HealthResponse, SkillSet, SalaryInfo, JDContent
from skill_engine  import get_skills, normalize_role
from salary_engine import get_salary
from jd_generator  import generate_jd
from data_loader   import available_roles
from config        import OPENAI_API_KEY, get_experience_level

router = APIRouter(prefix="/api")


# ── POST /api/generate ────────────────────────────────────────────────────────
@router.post("/generate", response_model=JDResponse, summary="Generate a full job description")
async def generate(req: JDRequest) -> JDResponse:
    t0       = time.perf_counter()
    warnings: list[str] = []

    # 1. Skills
    skills = get_skills(
        raw_role = req.role,
        years    = req.experience_years,
        location = req.location,
        use_llm  = req.use_llm,
        context  = req.context,
    )
    if not skills.get("llm_refined"):
        warnings.append("skills: dataset-only (LLM not applied)")

    # 2. Salary
    salary = get_salary(
        role     = skills["role"],
        years    = req.experience_years,
        location = req.location,
        currency = req.currency,
        skills   = skills["core"] + skills["tools"] + skills["emerging"],
    )

    # 3. JD
    jd = generate_jd(
        role     = skills["role"],
        level    = skills["level"],
        location = req.location,
        skills   = skills,
        salary   = salary,
        context  = req.context,
        tone     = req.tone,
        use_llm  = req.use_llm,
    )
    warnings.extend(jd.warnings or [])

    from salary_engine import fmt_salary
    return JDResponse(
        role        = skills["role"],
        level       = skills["level"],
        location    = req.location,
        duration_ms = int((time.perf_counter() - t0) * 1000),
        warnings    = warnings,
        skills = SkillSet(
            core         = skills["core"],
            tools        = skills["tools"],
            soft         = skills["soft"],
            emerging     = skills["emerging"],
            top_demanded = skills["top_demanded"],
            llm_refined  = skills.get("llm_refined", False),
        ),
        salary = SalaryInfo(
            min              = salary.salary_min,
            median           = salary.salary_median,
            max              = salary.salary_max,
            currency         = salary.currency,
            confidence       = salary.confidence,
            confidence_label = salary.confidence_label,
            skill_premium    = salary.skill_premium,
            formatted        = fmt_salary(salary),
            notes            = salary.notes,
        ),
        jd = JDContent(
            summary          = jd.summary,
            responsibilities = jd.responsibilities,
            requirements     = jd.requirements,
            nice_to_have     = jd.nice_to_have,
            word_count       = jd.word_count,
            confidence_score = jd.confidence_score,
            confidence_label = jd.confidence_label,
            used_llm         = jd.used_llm,
            warnings         = jd.warnings,
        ),
    )


# ── GET /api/health ───────────────────────────────────────────────────────────
@router.get("/health", response_model=HealthResponse, summary="Liveness check")
async def health() -> HealthResponse:
    return HealthResponse(
        status       = "ok",
        roles_loaded  = len(available_roles()),
        llm_enabled  = bool(OPENAI_API_KEY),
    )


# ── GET /api/roles ────────────────────────────────────────────────────────────
@router.get("/roles", summary="List supported roles")
async def roles() -> dict:
    return {"roles": available_roles()}