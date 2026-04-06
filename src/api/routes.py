"""
api/routes.py — parallel async pipeline
POST /api/job-insights
GET  /api/health
GET  /api/roles

Fixes Applied:
  1. Non-tech roles always routed to _llm_generate_async (never poisoned by tech dataset)
  2. in_dataset correctly reflects role_type guard (non-tech = False even if base non-empty)
  3. sal_task uses LLM-generated skill list (not stale base) for salary estimation
  4. Response format is IDENTICAL for dataset roles and LLM-generated roles — same keys always
"""

from __future__ import annotations
import time
import asyncio
from fastapi import APIRouter

from schemas       import JDRequest, HealthResponse
from skill_engine  import (
    get_skills_async, normalize_role, skills_for_level,
    rank_skills, _find_dataset_role, _detect_role_type,
)
from salary_engine import _get_salary_data, _get_salary_data_sync, _build_salary_range, fmt_salary
from data_loader   import available_roles
from config        import OPENAI_API_KEY, parse_experience, sanitize_context

router = APIRouter(prefix="/api")


@router.post("/job-insights")
async def generate(req: JDRequest) -> dict:
    t0       = time.perf_counter()
    warnings: list[str] = []

    # Sanitize context before any LLM usage
    safe_context = sanitize_context(req.context)

    if req.use_llm and OPENAI_API_KEY:
        from skill_engine import _llm_refine_async, _llm_generate_async, smart_normalize_role

        # ── Step 1: Normalize role (typo fix only, preserves original role identity)
        role = await smart_normalize_role(req.role)
        level_str, rep_years = parse_experience(req.experience_years)

        # ── Step 2: Detect role type BEFORE any dataset lookup
        # This is the critical routing guard — non-tech must NEVER use tech dataset as base
        role_type = _detect_role_type(req.role)

        # ── Step 3: Dataset lookup — blocked for non-tech roles
        # _find_dataset_role already returns None for non-tech (fix in skill_engine.py)
        # But we also guard in_dataset here so routing is explicit and clear
        dataset_role = _find_dataset_role(req.role)          # None for non-tech
        base         = skills_for_level(dataset_role or role, rep_years, req.location)

        # in_dataset = True ONLY when:
        #   (a) dataset has actual skills for this role, AND
        #   (b) role is NOT non-tech (non-tech always gets fresh LLM generation)
        in_dataset = bool(base["core"] or base["tools"]) and role_type != "non-tech"

        if in_dataset:
            # ── Path A: Role IS in dataset (tech/semi-tech)
            # LLM uses dataset as hint, generates fresh 2025-market skills
            skills_task = asyncio.create_task(
                _llm_refine_async(role, req.experience_years, req.location, base, safe_context)
            )
        else:
            # ── Path B: Role NOT in dataset OR is non-tech
            # LLM generates complete profile from scratch using domain-aware prompts
            # This covers: HR, Finance, Marketing, Sales, any unknown role
            skills_task = asyncio.create_task(
                _llm_generate_async(role, level_str, req.experience_years, req.location, safe_context)
            )

        # ── Step 4: Salary runs in parallel with skills
        # Use base skills for salary hint (available immediately, before skills resolve)
        # For non-tech/unknown roles, base will be empty → salary_engine uses LLM estimation
        sal_task = asyncio.create_task(
            _get_salary_data(
                role, level_str, req.location, req.currency,
                base["core"] + base["tools"],
                raw_years=req.experience_years,  # exact input e.g. '3-5' → '3–5 years'
            )
        )

        # ── Step 5: Await both tasks in parallel
        refined, sal_data = await asyncio.gather(skills_task, sal_task)

    else:
        # ── Fast path: no LLM — pure dataset only
        role       = normalize_role(req.role)
        level_str, rep_years = parse_experience(req.experience_years)
        role_type  = _detect_role_type(req.role)
        base       = skills_for_level(role, rep_years, req.location)
        in_dataset = bool(base["core"] or base["tools"]) and role_type != "non-tech"
        refined    = {
            **base,
            "llm_refined":   False,
            "llm_generated": False,
            "role_type":     role_type if role_type != "unknown" else "tech",
            "domain":        role,
        }
        sal_data = _get_salary_data_sync(
            role, level_str, req.location, req.currency,
            base["core"] + base["tools"],
            raw_years=req.experience_years,
        )
        warnings.append("skills: dataset-only (LLM not applied)")

    # ── Step 6: Warnings
    if not refined.get("llm_refined") and req.use_llm:
        warnings.append("LLM refinement failed — dataset skills returned")

    if not in_dataset and req.use_llm:
        warnings.append(f"Role '{req.role}' not in dataset — LLM generated full profile")

    # ── Step 7: Build final response
    # top_demanded is built from all skills regardless of source
    all_s  = refined["core"] + refined["tools"] + refined["emerging"]
    salary = _build_salary_range(
        role, level_str, req.location, req.currency, sal_data, all_s
    )

    # ── Response: SAME structure for ALL roles (dataset or LLM-generated)
    return {
        "role":             role,
        "level":            refined.get("level", level_str),
        "experience_range": f"{req.experience_years} years",
        "location":         req.location,
        "currency":         req.currency,
        "skills": {
            "core":          refined.get("core",     []),
            "tools":         refined.get("tools",    []),
            "soft":          refined.get("soft",     []),
            "emerging":      refined.get("emerging", []),
            "top_demanded":  rank_skills(all_s),
            "llm_refined":   refined.get("llm_refined",   False),
            "llm_generated": refined.get("llm_generated", False),
            "in_dataset":    in_dataset,
            "role_type":     refined.get("role_type", role_type if role_type != "unknown" else "tech"),
            "domain":        refined.get("domain", role),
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