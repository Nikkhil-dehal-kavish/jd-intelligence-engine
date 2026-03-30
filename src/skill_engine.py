"""
skill_engine.py — optimized
1. Role normalization   — alias map + fuzzy match
2. Skill cleaning       — deduplicate
3. Experience mapping   — dataset lookup
4. Demand scoring       — O(1) precomputed index
5. LLM refinement/generation — async OpenAI
"""

from __future__ import annotations
import re
import json
import asyncio
from difflib import get_close_matches
from functools import lru_cache
from typing import Optional

try:
    from openai import AsyncOpenAI
    _OPENAI = True
except ImportError:
    _OPENAI = False

from config import (
    SUPPORTED_ROLES, OPENAI_API_KEY,
    LLM_MODEL, LLM_MAX_TOKENS, LLM_TEMPERATURE,
    get_experience_level, parse_experience,
)
from data_loader import get_profile


# ── Role alias map ────────────────────────────────────────────────────────────
_ALIASES: dict[str, str] = {
    "full stack": "Full Stack Developer", "fullstack": "Full Stack Developer",
    "full-stack": "Full Stack Developer", "full stack dev": "Full Stack Developer",
    "full stack engineer": "Full Stack Developer",
    "frontend": "Frontend Developer", "front end": "Frontend Developer",
    "front-end": "Frontend Developer", "react developer": "Frontend Developer",
    "angular developer": "Frontend Developer", "ui developer": "Frontend Developer",
    "frontend engineer": "Frontend Developer",
    "backend": "Backend Developer", "back end": "Backend Developer",
    "back-end": "Backend Developer", "node developer": "Backend Developer",
    "python developer": "Backend Developer", "java developer": "Backend Developer",
    "api developer": "Backend Developer", "backend engineer": "Backend Developer",
    "devops": "DevOps Engineer", "dev ops": "DevOps Engineer",
    "sre": "DevOps Engineer", "cloud engineer": "DevOps Engineer",
    "site reliability": "DevOps Engineer", "infrastructure engineer": "DevOps Engineer",
    "data scientist": "Data Scientist", "data science": "Data Scientist",
    "ml scientist": "Data Scientist",
    "ml engineer": "Machine Learning Engineer", "mle": "Machine Learning Engineer",
    "machine learning": "Machine Learning Engineer", "ai engineer": "Machine Learning Engineer",
    "data analyst": "Data Analyst", "business analyst": "Data Analyst",
    "bi analyst": "Data Analyst",
    "mobile developer": "Mobile App Developer", "mobile app": "Mobile App Developer",
    "android developer": "Mobile App Developer", "ios developer": "Mobile App Developer",
    "flutter developer": "Mobile App Developer",
    "software engineer": "Software Engineer", "software developer": "Software Engineer",
    "sde": "Software Engineer", "sde1": "Software Engineer", "sde2": "Software Engineer",
    "project manager": "Project Manager", "pm": "Project Manager",
    "scrum master": "Project Manager", "delivery manager": "Project Manager",
}

# ── Demand scores — precomputed O(1) index ────────────────────────────────────
_SCORES_RAW: dict[str, int] = {
    "large language model": 98, "agentic-ai": 97, "generative-ai": 96,
    "ai-agents": 95, "rag pipelines": 94, "llm fine-tuning": 93,
    "prompt engineering": 90, "vector-database": 89, "pytorch": 88,
    "kubernetes": 92, "terraform": 91, "docker": 90, "aws": 89,
    "gitops": 87, "platform engineering": 86, "argocd": 82,
    "system-design": 93, "rust": 88, "go": 86, "fastapi": 85,
    "kafka": 84, "graphql": 80, "redis": 82,
    "react": 90, "typescript": 92, "next": 88, "tailwind css": 83,
    "apache spark": 85, "dbt": 87, "snowflake": 86, "python": 95,
    "sql": 88, "flutter": 85, "kotlin": 82, "swift": 80,
    "tensorflow": 82, "langchain": 85, "databricks": 84,
    "leadership": 70, "problem solving": 72, "agile & scrum methodologies": 75,
}
_DEFAULT_SCORE = 60

# Pre-normalised key → score for O(1) exact lookup
_SCORE_INDEX: dict[str, int] = {}
# Sorted list of (nkey, score) for substring fallback — built once
_SCORE_LIST: list[tuple[str, int]] = []

def _nkey(s: str) -> str:
    return re.sub(r"[\s\-_./()]+", "", s.strip().lower())

def _build_score_index() -> None:
    for name, score in _SCORES_RAW.items():
        _SCORE_INDEX[_nkey(name)] = score
    _SCORE_LIST.extend(sorted(_SCORE_INDEX.items(), key=lambda x: -x[1]))

_build_score_index()

# Pre-compiled regex for clean_skills
_MULTI_SEP = re.compile(r"[\s\-_./()]+")


# ── Noise set (lowercase) ─────────────────────────────────────────────────────
_NOISE: frozenset[str] = frozenset({
    "bioinformatics", "raspberry pi", "markdown",
    "pandas-dataframe", "whisper-ai", "gemini-ai",
    "apache-airflow", "amazon web services",
    "google-cloud-vertex-ai", "containerization tools (docker)",
    "version control (git)",
})


# ── 1. Role normalization ─────────────────────────────────────────────────────
@lru_cache(maxsize=256)
def normalize_role(raw: str) -> str:
    cleaned = raw.strip().lower()
    if cleaned in _ALIASES:
        return _ALIASES[cleaned]
    for alias, canonical in _ALIASES.items():
        if alias in cleaned:
            return canonical
    matches = get_close_matches(cleaned, [r.lower() for r in SUPPORTED_ROLES], n=1, cutoff=0.6)
    if matches:
        return SUPPORTED_ROLES[[r.lower() for r in SUPPORTED_ROLES].index(matches[0])]
    return raw.strip().title()


# ── 2. Skill cleaning ─────────────────────────────────────────────────────────
def clean_skills(skills: list[str]) -> list[str]:
    seen, out = set(), []
    for s in skills:
        s = s.strip()
        if len(s) < 2:
            continue
        k = _nkey(s)
        if k not in seen:
            seen.add(k)
            out.append(s)
    return out


# ── 3. Experience mapping ─────────────────────────────────────────────────────
def skills_for_level(role: str, years, location: str = "India") -> dict:
    level, _yr = parse_experience(years)
    profile = get_profile(role, level, location)
    if not profile:
        return {"core": [], "tools": [], "soft": [], "emerging": [], "level": level}
    s = profile["skills"]
    noise = _NOISE
    return {
        "core":     clean_skills(s.get("core", [])),
        "tools":    clean_skills([t for t in s.get("tools", []) if t.lower() not in noise]),
        "soft":     clean_skills(s.get("soft", [])),
        "emerging": clean_skills(s.get("emerging", [])),
        "level":    level,
    }


# ── 4. Demand scoring — O(1) ──────────────────────────────────────────────────
def score_skill(skill: str) -> int:
    k = _nkey(skill)
    # exact match O(1)
    score = _SCORE_INDEX.get(k)
    if score is not None:
        return score
    # substring fallback — sorted by score desc, return first match
    for nk, sc in _SCORE_LIST:
        if nk in k or k in nk:
            return max(sc - 5, _DEFAULT_SCORE)
    return _DEFAULT_SCORE


def rank_skills(skills: list[str], top_n: int = 15) -> list[dict]:
    return sorted(
        [{"skill": s, "demand_score": score_skill(s)} for s in skills],
        key=lambda x: x["demand_score"],
        reverse=True,
    )[:top_n]


# ── 5. Async LLM helpers ──────────────────────────────────────────────────────
def _openai_client() -> "AsyncOpenAI | None":
    if not (OPENAI_API_KEY and _OPENAI):
        return None
    return AsyncOpenAI(api_key=OPENAI_API_KEY)


async def _llm_refine_async(role: str, years, location: str,
                             base: dict, context: Optional[str]) -> dict:
    client = _openai_client()
    if not client:
        return {**base, "llm_refined": False}

    level = base.get("level", parse_experience(years)[0])
    ctx   = f"\nExtra context: {context}" if context else ""
    prompt = f"""Senior technical recruiter — 2025 job market.

Role: {role} | Level: {level} ({years} yrs) | Location: {location}{ctx}

Dataset skills:
core: {', '.join(base['core'][:12])}
tools: {', '.join(base['tools'][:12])}
soft: {', '.join(base['soft'][:8])}
emerging: {', '.join(base['emerging'][:8])}

Keep relevant, remove mismatches, add ≤5 missing per category.
Limits: core≤20, tools≤18, soft≤8, emerging≤8.

Return ONLY valid JSON:
{{"core":[],"tools":[],"soft":[],"emerging":[],"refinement_notes":"one sentence"}}"""

    try:
        resp = await client.chat.completions.create(
            model=LLM_MODEL, max_tokens=LLM_MAX_TOKENS, temperature=LLM_TEMPERATURE,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        refined = json.loads(resp.choices[0].message.content)
        for k in ("core", "tools", "soft", "emerging"):
            if not isinstance(refined.get(k), list):
                raise ValueError(f"Missing key: {k}")
        return {**refined, "level": level, "llm_refined": True}
    except Exception as e:
        return {**base, "llm_refined": False, "refinement_error": str(e)}


async def _llm_generate_async(role: str, level: str, years,
                               location: str, context: Optional[str]) -> dict:
    client = _openai_client()
    if not client:
        return {"core": [], "tools": [], "soft": [], "emerging": [],
                "level": level, "llm_refined": False,
                "refinement_notes": "LLM unavailable"}

    ctx    = f"\nExtra context: {context}" if context else ""
    prompt = f"""Senior technical recruiter — 2025 market knowledge.

Role: {role} | Level: {level} ({years} yrs) | Location: {location}{ctx}

Generate an accurate skill profile based on real job market data.
- core: fundamental technical skills (max 20)
- tools: specific tools/frameworks/platforms (max 18)
- soft: interpersonal skills (max 8)
- emerging: trending 2025 skills (max 8)
Match depth to experience level. Use real skill names from job postings.

Return ONLY valid JSON:
{{"core":[],"tools":[],"soft":[],"emerging":[],"refinement_notes":"one sentence"}}"""

    try:
        resp = await client.chat.completions.create(
            model=LLM_MODEL, max_tokens=LLM_MAX_TOKENS, temperature=0.4,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        result = json.loads(resp.choices[0].message.content)
        for k in ("core", "tools", "soft", "emerging"):
            if not isinstance(result.get(k), list):
                raise ValueError(f"Missing key: {k}")
        return {**result, "level": level, "llm_refined": True, "llm_generated": True}
    except Exception as e:
        return {"core": [], "tools": [], "soft": [], "emerging": [],
                "level": level, "llm_refined": False,
                "refinement_notes": f"LLM failed: {e}"}


async def llm_estimate_salary_async(role: str, level: str,
                                     location: str, skills: list) -> Optional[dict]:
    client = _openai_client()
    if not client:
        return None

    _india = ("india","bangalore","bengaluru","mumbai","delhi",
              "hyderabad","pune","chennai","ncr","gurgaon","noida")
    currency   = "INR" if any(k in location.lower() for k in _india) else "USD"
    top_skills = ", ".join(s["skill"] for s in rank_skills(skills[:15], top_n=8)) if skills else role

    prompt = f"""Compensation analyst — 2025 market data.

Role: {role} | Level: {level} | Location: {location}
Key skills: {top_skills} | Currency: {currency}

Provide realistic salary range (annual, {currency}).
Return ONLY valid JSON:
{{"min":0,"median":0,"max":0,"currency":"{currency}","confidence":0.0,"notes":"one sentence"}}"""

    try:
        resp = await client.chat.completions.create(
            model=LLM_MODEL, max_tokens=512, temperature=0.2,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        result = json.loads(resp.choices[0].message.content)
        for k in ("min", "median", "max", "currency"):
            if k not in result:
                raise ValueError(f"Missing key: {k}")
        return result
    except Exception:
        return None


# Sync wrappers for salary_engine (called from sync context)
def llm_estimate_salary(role: str, level: str, location: str, skills: list) -> Optional[dict]:
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                future = ex.submit(asyncio.run, llm_estimate_salary_async(role, level, location, skills))
                return future.result(timeout=15)
        return asyncio.run(llm_estimate_salary_async(role, level, location, skills))
    except Exception:
        return None


# ── Public async API ──────────────────────────────────────────────────────────
async def get_skills_async(
    raw_role: str,
    years,
    location:  str           = "India",
    use_llm:   bool          = True,
    context:   Optional[str] = None,
) -> dict:
    role             = normalize_role(raw_role)
    level_str, rep_years = parse_experience(years)
    base             = skills_for_level(role, rep_years, location)
    in_dataset       = bool(base["core"] or base["tools"])

    if not use_llm:
        refined = {**base, "llm_refined": False, "llm_generated": False}
    elif in_dataset:
        refined = await _llm_refine_async(role, years, location, base, context)
    else:
        refined = await _llm_generate_async(role, level_str, years, location, context)

    all_s = refined["core"] + refined["tools"] + refined["emerging"]
    return {
        "role":             role,
        "level":            refined.get("level", level_str),
        "core":             refined["core"],
        "tools":            refined["tools"],
        "soft":             refined["soft"],
        "emerging":         refined["emerging"],
        "top_demanded":     rank_skills(all_s),
        "llm_refined":      refined.get("llm_refined", False),
        "llm_generated":    refined.get("llm_generated", False),
        "in_dataset":       in_dataset,
        "refinement_notes": refined.get("refinement_notes", ""),
    }


# Sync fallback
def get_skills(raw_role: str, years, location: str = "India",
               use_llm: bool = True, context: Optional[str] = None) -> dict:
    try:
        return asyncio.run(get_skills_async(raw_role, years, location, use_llm, context))
    except RuntimeError:
        # Already in event loop — use sync path
        role         = normalize_role(raw_role)
        level_str, rep_years = parse_experience(years)
        base         = skills_for_level(role, rep_years, location)
        in_dataset   = bool(base["core"] or base["tools"])
        all_s        = base["core"] + base["tools"] + base["emerging"]
        return {
            "role": role, "level": level_str,
            "core": base["core"], "tools": base["tools"],
            "soft": base["soft"], "emerging": base["emerging"],
            "top_demanded": rank_skills(all_s),
            "llm_refined": False, "llm_generated": False,
            "in_dataset": in_dataset, "refinement_notes": "",
        }