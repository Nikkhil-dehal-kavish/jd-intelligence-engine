"""
skill_engine.py
1. Role normalization   — "Sr DevOps Engg" → "DevOps Engineer"
2. Skill cleaning       — deduplicate, strip junk
3. Experience mapping   — Junior / Mid / Senior skill sets
4. Demand scoring       — 0–100 per skill
5. LLM refinement       — Claude enriches + personalizes
"""

from __future__ import annotations
import re
import json
from difflib import get_close_matches
from typing import Optional

try:
    from openai import OpenAI
    _OPENAI = True
except ImportError:
    _OPENAI = False

from config import (
    SUPPORTED_ROLES, OPENAI_API_KEY,
    LLM_MODEL, LLM_MAX_TOKENS, LLM_TEMPERATURE,
    get_experience_level,
)
from data_loader import get_profile


# ── Role alias map ────────────────────────────────────────────────────────────
_ALIASES: dict[str, str] = {
    # Full Stack
    "full stack": "Full Stack Developer", "fullstack": "Full Stack Developer",
    "full-stack": "Full Stack Developer", "full stack dev": "Full Stack Developer",
    "full stack engineer": "Full Stack Developer",
    # Frontend
    "frontend": "Frontend Developer", "front end": "Frontend Developer",
    "front-end": "Frontend Developer", "react developer": "Frontend Developer",
    "angular developer": "Frontend Developer", "ui developer": "Frontend Developer",
    "frontend engineer": "Frontend Developer",
    # Backend
    "backend": "Backend Developer", "back end": "Backend Developer",
    "back-end": "Backend Developer", "node developer": "Backend Developer",
    "python developer": "Backend Developer", "java developer": "Backend Developer",
    "api developer": "Backend Developer", "backend engineer": "Backend Developer",
    # DevOps
    "devops": "DevOps Engineer", "dev ops": "DevOps Engineer",
    "sre": "DevOps Engineer", "cloud engineer": "DevOps Engineer",
    "site reliability": "DevOps Engineer", "infrastructure engineer": "DevOps Engineer",
    # Data Scientist
    "data scientist": "Data Scientist", "data science": "Data Scientist",
    "ml scientist": "Data Scientist",
    # ML Engineer
    "ml engineer": "Machine Learning Engineer", "mle": "Machine Learning Engineer",
    "machine learning": "Machine Learning Engineer",
    "ai engineer": "Machine Learning Engineer",
    # Data Analyst
    "data analyst": "Data Analyst", "business analyst": "Data Analyst",
    "bi analyst": "Data Analyst",
    # Mobile
    "mobile developer": "Mobile App Developer", "mobile app": "Mobile App Developer",
    "android developer": "Mobile App Developer", "ios developer": "Mobile App Developer",
    "flutter developer": "Mobile App Developer",
    # Software Engineer
    "software engineer": "Software Engineer", "software developer": "Software Engineer",
    "sde": "Software Engineer", "sde1": "Software Engineer", "sde2": "Software Engineer",
    # Project Manager
    "project manager": "Project Manager", "pm": "Project Manager",
    "scrum master": "Project Manager", "delivery manager": "Project Manager",
}

# ── Demand scores (2025 market) ───────────────────────────────────────────────
_SCORES: dict[str, int] = {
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


# ── Helpers ───────────────────────────────────────────────────────────────────
def _nkey(s: str) -> str:
    return re.sub(r"[\s\-_./()]+", "", s.strip().lower())


# ── 1. Role normalization ─────────────────────────────────────────────────────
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


# ── Noise — irrelevant / duplicate skills to strip from tools ─────────────────
_NOISE: set[str] = {
    "bioinformatics", "raspberry pi", "markdown",
    "pandas-dataframe",               # duplicate of pandas
    "whisper-ai", "gemini-ai",        # products, not skills
    "apache-airflow",                 # duplicate of airflow
    "amazon web services",            # duplicate of aws
    "google-cloud-vertex-ai",         # duplicate of vertex-ai
    "containerization tools (docker)",# duplicate of docker
    "version control (git)",          # duplicate of git
}


# ── 3. Experience mapping ─────────────────────────────────────────────────────
def skills_for_level(role: str, years: int, location: str = "India") -> dict:
    level   = get_experience_level(years)
    profile = get_profile(role, level, location)
    if not profile:
        return {"core": [], "tools": [], "soft": [], "emerging": [], "level": level}
    s = profile["skills"]
    return {
        "core":     clean_skills(s.get("core", [])),
        "tools":    clean_skills([t for t in s.get("tools", []) if t.lower() not in _NOISE]),
        "soft":     clean_skills(s.get("soft", [])),
        "emerging": clean_skills(s.get("emerging", [])),
        "level":    level,
    }


# ── 4. Demand scoring ─────────────────────────────────────────────────────────
def score_skill(skill: str) -> int:
    k = _nkey(skill)
    for name, score in _SCORES.items():
        if _nkey(name) == k:
            return score
    for name, score in _SCORES.items():
        if _nkey(name) in k or k in _nkey(name):
            return max(score - 5, _DEFAULT_SCORE)
    return _DEFAULT_SCORE


def rank_skills(skills: list[str], top_n: int = 15) -> list[dict]:
    return sorted(
        [{"skill": s, "demand_score": score_skill(s)} for s in skills],
        key=lambda x: x["demand_score"],
        reverse=True,
    )[:top_n]


# ── 5. LLM refinement ─────────────────────────────────────────────────────────
def _llm_refine(role: str, years: int, location: str, base: dict, context: Optional[str]) -> dict:
    if not (OPENAI_API_KEY and _OPENAI):
        return {**base, "llm_refined": False}

    level  = base.get("level", get_experience_level(years))
    ctx    = f"\nExtra context: {context}" if context else ""
    prompt = f"""Senior technical recruiter — 2025 job market.

Role: {role} | Level: {level} ({years} yrs) | Location: {location}{ctx}

Dataset skills:
core: {', '.join(base['core'][:12])}
tools: {', '.join(base['tools'][:12])}
soft: {', '.join(base['soft'][:8])}
emerging: {', '.join(base['emerging'][:8])}

Task: keep relevant, remove mismatches, add ≤5 missing per category.
Limits: core≤20, tools≤18, soft≤8, emerging≤8.

Return ONLY valid JSON:
{{"core":[],"tools":[],"soft":[],"emerging":[],"refinement_notes":"one sentence"}}"""

    try:
        client   = OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=LLM_MODEL,
            max_tokens=LLM_MAX_TOKENS,
            temperature=LLM_TEMPERATURE,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        refined = json.loads(response.choices[0].message.content)
        for k in ("core", "tools", "soft", "emerging"):
            if not isinstance(refined.get(k), list):
                raise ValueError(f"Missing key: {k}")
        return {**refined, "level": level, "llm_refined": True}
    except Exception as e:
        return {**base, "llm_refined": False, "refinement_error": str(e)}


# ── Public API ────────────────────────────────────────────────────────────────
def get_skills(
    raw_role:  str,
    years:     int,
    location:  str            = "India",
    use_llm:   bool           = True,
    context:   Optional[str]  = None,
) -> dict:
    role    = normalize_role(raw_role)
    base    = skills_for_level(role, years, location)
    refined = _llm_refine(role, years, location, base, context) if use_llm else {**base, "llm_refined": False}
    all_s   = refined["core"] + refined["tools"] + refined["emerging"]

    return {
        "role":              role,
        "level":             refined.get("level", "Mid"),
        "core":              refined["core"],
        "tools":             refined["tools"],
        "soft":              refined["soft"],
        "emerging":          refined["emerging"],
        "top_demanded":      rank_skills(all_s),
        "llm_refined":       refined.get("llm_refined", False),
        "refinement_notes":  refined.get("refinement_notes", ""),
    }