"""
skill_engine.py — Clean architecture, LLM-first skill generation.

Fixes Applied:
  1. _find_dataset_role() → returns None for non-tech roles (no poisoned tech dataset lookups)
  2. get_skills_async() → non-tech roles always skip in_dataset path → go to _llm_generate_async
  3. _llm_refine_async() → example_hint blocked for non-tech roles (no tech hints leaked to LLM)
  4. Hardcoded _detect_role_type() — no LLM dependency for non-tech detection
  5. _filter_non_tech_skills always runs for non-tech roles (safety net)
  6. smart_normalize_role preserves user role, expands short forms
  7. Singleton AsyncOpenAI client
  8. Context sanitized before LLM injection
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
    parse_experience, sanitize_context,
)
from data_loader import get_profile


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — Static lookup tables
# ─────────────────────────────────────────────────────────────────────────────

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
    "data analyst": "Data Analyst", "bi analyst": "Data Analyst",
    "mobile developer": "Mobile App Developer", "mobile app": "Mobile App Developer",
    "android developer": "Mobile App Developer", "ios developer": "Mobile App Developer",
    "flutter developer": "Mobile App Developer",
    "software engineer": "Software Engineer", "software developer": "Software Engineer",
    "sde": "Software Engineer", "sde1": "Software Engineer", "sde2": "Software Engineer",
    "project manager": "Project Manager", "pm": "Project Manager",
    "scrum master": "Project Manager", "delivery manager": "Project Manager",
    "product manager": "Project Manager",
}

_NON_TECH_EXPANSIONS: dict[str, str] = {
    "hr": "Human Resources Manager",
    "hrbp": "HR Business Partner",
    "ta": "Talent Acquisition Specialist",
    "recruiter": "Talent Acquisition Specialist",
    "human resource": "Human Resources Manager",
    "human resources": "Human Resources Manager",
    "human resources manager": "Human Resources Manager",
    "hr manager": "Human Resources Manager",
    "hr executive": "Human Resources Executive",
    "payroll": "Payroll Specialist",
    "payroll specialist": "Payroll Specialist",
    "finance": "Finance Manager",
    "finance manager": "Finance Manager",
    "ca": "Chartered Accountant",
    "chartered accountant": "Chartered Accountant",
    "accountant": "Accountant",
    "auditor": "Auditor",
    "marketing": "Marketing Manager",
    "marketing manager": "Marketing Manager",
    "sales": "Sales Manager",
    "sales manager": "Sales Manager",
    "bd": "Business Development Manager",
    "business development": "Business Development Manager",
    "ops": "Operations Manager",
    "operations": "Operations Manager",
    "operations manager": "Operations Manager",
    "legal": "Legal Counsel",
    "legal counsel": "Legal Counsel",
    "compliance": "Compliance Officer",
    "compliance officer": "Compliance Officer",
    "procurement": "Procurement Manager",
    "procurement manager": "Procurement Manager",
    "supply chain": "Supply Chain Manager",
    "supply chain manager": "Supply Chain Manager",
    "content": "Content Writer",
    "content writer": "Content Writer",
    "copywriter": "Copywriter",
    "graphic designer": "Graphic Designer",
    "interior designer": "Interior Designer",
    "teacher": "Teacher",
    "professor": "Professor",
    "nurse": "Nurse",
    "doctor": "Doctor",
    "pharmacist": "Pharmacist",
    "journalist": "Journalist",
    "editor": "Editor",
    "photographer": "Photographer",
    "architect": "Architect",
    "civil engineer": "Civil Engineer",
    "mechanical engineer": "Mechanical Engineer",
    "electrical engineer": "Electrical Engineer",
}

# ── Hardcoded non-tech detection — checked BEFORE any LLM call ───────────────
_NON_TECH_KEYWORDS: frozenset[str] = frozenset({
    "hr", "human resource", "human resources", "talent acquisition", "recruitment",
    "payroll", "onboarding", "employee relations", "hrbp",
    "finance", "accounting", "chartered accountant", "auditor", "taxation",
    "bookkeeper", "accounts payable", "accounts receivable", "cfo",
    "marketing", "brand", "advertising", "copywriter", "content writer",
    "public relations", "social media manager", "seo specialist",
    "sales", "business development", "account executive", "relationship manager",
    "operations", "supply chain", "logistics", "procurement", "warehouse",
    "legal", "compliance", "paralegal", "advocate", "lawyer", "attorney",
    "teacher", "professor", "trainer", "instructor", "tutor", "education",
    "nurse", "doctor", "pharmacist", "therapist", "dietitian", "physiotherapist",
    "architect", "civil engineer", "mechanical engineer", "electrical engineer",
    "interior designer", "graphic designer", "fashion designer",
    "journalist", "editor", "photographer", "videographer",
    "chef", "hospitality", "hotel manager", "event manager",
    "receptionist", "admin", "administrative", "office manager", "secretary",
    "customer support", "customer service", "call center",
    "accountant", "auditor",
})

_SEMI_TECH_KEYWORDS: frozenset[str] = frozenset({
    "data analyst", "bi analyst", "business analyst", "product manager",
    "product owner", "digital marketing", "ux researcher", "ux designer",
    "ui/ux", "technical writer", "scrum master", "agile coach",
    "quality analyst", "qa analyst", "technical recruiter",
})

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
_SCORE_INDEX: dict[str, int] = {}
_SCORE_LIST:  list[tuple[str, int]] = []

_NOISE: frozenset[str] = frozenset({
    "bioinformatics", "raspberry pi", "markdown", "pandas-dataframe",
    "whisper-ai", "gemini-ai", "apache-airflow", "amazon web services",
    "google-cloud-vertex-ai", "containerization tools (docker)", "version control (git)",
})

_PURE_TECH: frozenset[str] = frozenset({
    "java", "python", "javascript", "typescript", "c#", "c++", "golang", "rust",
    "react", "angular", "vue", "node.js", "django", "flask", "fastapi", "spring",
    "html/css", "html", "css", "jquery", "docker", "kubernetes", "terraform",
    "ansible", "jenkins", "devops", "aws", "azure", "google cloud platform", "gcp",
    "microservices", "containerization", "restful apis", "api development",
    "graphql", "grpc", "machine learning", "deep learning", "neural network",
    "data structures", "algorithms", "system design", "networking",
    "software development life cycle", "sdlc", "software testing",
    "blockchain", "quantum computing", "edge computing",
    "robotic process automation", "augmented reality",
    "natural language processing", "apache kafka", "redis", "selenium",
    "postman", "git", "github", "visual studio", "eclipse", "figma",
    "spring boot", "mongodb", "mysql", "postgresql", "sql server",
    "tensorflow", "pytorch", "keras", "scikit-learn",
    "mobile development", "swift", "kotlin", "flutter", "react native",
    "cloud computing", "cybersecurity", "penetration testing",
    "ci/cd", "continuous integration", "continuous deployment",
    "virtual reality", "vr", "ar",
})


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — Startup initialization
# ─────────────────────────────────────────────────────────────────────────────

def _nkey(s: str) -> str:
    return re.sub(r"[\s\-_./()]+", "", s.strip().lower())

def _build_score_index() -> None:
    for name, score in _SCORES_RAW.items():
        _SCORE_INDEX[_nkey(name)] = score
    _SCORE_LIST.extend(sorted(_SCORE_INDEX.items(), key=lambda x: -x[1]))

_build_score_index()


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — Pure utility functions (no LLM, no I/O)
# ─────────────────────────────────────────────────────────────────────────────

def clean_role_typos(raw: str) -> str:
    s = re.sub(r"\s+", " ", raw.strip())
    _TYPOS = {
        "resuource": "resource", "resourse": "resource",
        "managment": "management", "managemnt": "management",
        "enginner": "engineer",   "engneer": "engineer",
        "develper": "developer",  "devloper": "developer",
        "anlyst": "analyst",      "analst": "analyst",
        "sceintest": "scientist", "sceintist": "scientist",
        "markting": "marketing",  "recrutment": "recruitment",
        "finace": "finance",      "finanace": "finance",
    }
    for typo, fix in _TYPOS.items():
        s = re.sub(typo, fix, s, flags=re.IGNORECASE)
    return s


def _detect_role_type(role: str) -> str:
    """
    Hardcoded role type detection — runs BEFORE any LLM call.
    Returns: "non-tech" | "semi-tech" | "tech" | "unknown"
    """
    low = role.strip().lower()

    # Check semi-tech first (more specific keywords)
    for kw in _SEMI_TECH_KEYWORDS:
        if kw in low:
            return "semi-tech"

    # Check non-tech
    for kw in _NON_TECH_KEYWORDS:
        if kw in low:
            return "non-tech"

    # Check if it's a known tech alias
    if low in _ALIASES or any(a in low for a in _ALIASES):
        return "tech"

    # Unknown — let LLM decide later
    return "unknown"


@lru_cache(maxsize=512)
def normalize_role(raw: str) -> str:
    """Sync fast-path normalization (non-LLM path only)."""
    raw     = clean_role_typos(raw)
    cleaned = raw.strip().lower()

    if cleaned in _NON_TECH_EXPANSIONS:
        return _NON_TECH_EXPANSIONS[cleaned]

    if cleaned in _ALIASES:
        return _ALIASES[cleaned]

    for alias, canonical in _ALIASES.items():
        if re.search(r"\b" + re.escape(alias) + r"\b", cleaned):
            return canonical

    matches = get_close_matches(cleaned, [r.lower() for r in SUPPORTED_ROLES], n=1, cutoff=0.88)
    if matches:
        matched       = matches[0]
        input_words   = {w for w in cleaned.split() if len(w) > 3}
        matched_words = {w for w in matched.split() if len(w) > 3}
        if input_words and input_words.issubset(matched_words):
            return SUPPORTED_ROLES[[r.lower() for r in SUPPORTED_ROLES].index(matched)]

    return raw.strip().title()


def _find_dataset_role(raw: str) -> str | None:
    """
    Find matching dataset role for hint lookup only.

    FIX #1: Non-tech roles must NEVER match into the tech dataset.
    The tech dataset contains software/engineering roles only — matching
    "Human Resources" against it returns a tech role profile (Software Engineer
    fallback), which poisons the LLM with wrong example skills.
    """
    # FIX #1 — Early exit for non-tech roles
    if _detect_role_type(raw) == "non-tech":
        return None

    cleaned = clean_role_typos(raw).strip().lower()

    if cleaned in _ALIASES:
        return _ALIASES[cleaned]
    for alias, canonical in _ALIASES.items():
        if re.search(r"\b" + re.escape(alias) + r"\b", cleaned):
            return canonical

    matches = get_close_matches(cleaned, [r.lower() for r in SUPPORTED_ROLES], n=1, cutoff=0.80)
    if matches:
        return SUPPORTED_ROLES[[r.lower() for r in SUPPORTED_ROLES].index(matches[0])]
    return None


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


def skills_for_level(role: str, years, location: str = "India") -> dict:
    level, _ = parse_experience(years)
    profile  = get_profile(role, level, location)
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


def score_skill(skill: str) -> int:
    k = _nkey(skill)
    s = _SCORE_INDEX.get(k)
    if s is not None:
        return s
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


def _filter_non_tech_skills(skills: dict) -> dict:
    """
    Hard-remove tech skills from non-tech role responses.

    Uses BOTH blocklist (pure tech keywords) AND a secondary pattern check
    so vague tech terms like 'Artificial Intelligence', 'Blockchain',
    'IoT', 'Edge Computing', 'Quantum Computing', 'Augmented Reality'
    are also caught — these were slipping through the old exact-match blocklist.
    """
    _norm = {t.replace(" ", "").replace("-", "").lower() for t in _PURE_TECH}

    # Extended blocklist — catches fuzzy/verbose tech terms the LLM uses
    _EXTENDED_BLOCK_PATTERNS = [
        "artificial intelligence", "machine learning", "deep learning",
        "blockchain", "quantum", "augmented reality", "virtual reality",
        "internet of things", "iot", "edge computing", "cloud computing",
        "neural network", "computer vision", "natural language",
        "robotic process", "programming", "software development",
        "devops", "api", "microservice", "containeriz", "kubernetes",
        "docker", "terraform", "ansible", "jenkins", "ci/cd",
        "aws", "azure", "gcp", "google cloud", "version control",
        "git", "github", "agile methodology", "scrum methodology",
        "data structures", "algorithms", "system design",
        "cybersecurity", "penetration", "sustainable technology",
    ]

    def is_tech(s: str) -> bool:
        sl = s.lower().replace(" ", "").replace("-", "")
        # Check exact blocklist
        if any(t in sl for t in _norm):
            return True
        # Check extended pattern blocklist
        sl_spaced = s.lower()
        if any(pat in sl_spaced for pat in _EXTENDED_BLOCK_PATTERNS):
            return True
        return False

    def clean(lst: list) -> list:
        return [s for s in lst if not is_tech(s)]

    return {
        **skills,
        "core":     clean(skills.get("core",     [])),
        "tools":    clean(skills.get("tools",    [])),
        "emerging": clean(skills.get("emerging", [])),
        "soft":     skills.get("soft", []),
    }


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — Singleton OpenAI client
# ─────────────────────────────────────────────────────────────────────────────

_client_instance: Optional["AsyncOpenAI"] = None

def _openai_client() -> "AsyncOpenAI | None":
    global _client_instance
    if not (OPENAI_API_KEY and _OPENAI):
        return None
    if _client_instance is None:
        _client_instance = AsyncOpenAI(api_key=OPENAI_API_KEY)
    return _client_instance


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — LLM async functions
# ─────────────────────────────────────────────────────────────────────────────

async def _llm_normalize_role(raw: str) -> str:
    """LLM fixes typos + expands abbreviations — preserves actual role."""
    client = _openai_client()
    if not client:
        return raw.strip().title()
    try:
        resp = await client.chat.completions.create(
            model=LLM_MODEL, max_tokens=80, temperature=0.1,
            messages=[{"role": "user", "content": f"""Fix typos and expand this job role to its full standard name.
Input: "{raw}"
Rules: fix spelling, expand abbreviations, keep domain correct (HR ≠ tech), preserve the original role identity.
Do NOT map to a different role (e.g. "Python Developer" stays "Python Developer", not "Backend Developer").
Return ONLY JSON: {{"role":"string","confidence":0.0}}"""}],
            response_format={"type": "json_object"},
        )
        r = json.loads(resp.choices[0].message.content)
        if float(r.get("confidence", 0)) >= 0.75:
            return r.get("role", raw.strip().title())
    except Exception:
        pass
    return raw.strip().title()


async def smart_normalize_role(raw: str) -> str:
    """
    Async role normalizer — preserves user's intended role.
    1. Expands known short forms (non-tech + tech)
    2. LLM fixes typos only for unknown roles
    """
    cleaned = clean_role_typos(raw).strip()
    low     = cleaned.lower()

    # Expand non-tech short forms FIRST (hardcoded, no LLM needed)
    if low in _NON_TECH_EXPANSIONS:
        return _NON_TECH_EXPANSIONS[low]

    # For everything else — LLM cleans typos only
    if len(cleaned) > 2:
        return await _llm_normalize_role(cleaned)

    return cleaned.title()


async def _llm_classify_role(client, role: str) -> dict:
    """LLM classify — used ONLY when hardcoded detection returns 'unknown'."""
    try:
        resp = await client.chat.completions.create(
            model=LLM_MODEL, max_tokens=150, temperature=0.1,
            messages=[{"role": "user", "content": f"""Classify this job role.

Role: "{role}"

- "tech" → software/ML/data engineers, developers, DevOps, cloud, mobile
- "semi-tech" → data analyst, BI analyst, product manager, digital marketer, UX researcher, business analyst
- "non-tech" → HR, finance, accounting, marketing manager, sales, legal, operations, supply chain, content writer, graphic designer, procurement, teacher, nurse, doctor, architect, civil/mechanical/electrical engineer

Return ONLY JSON:
{{"type":"tech|semi-tech|non-tech","domain":"string","description":"one line"}}"""}],
            response_format={"type": "json_object"},
        )
        r = json.loads(resp.choices[0].message.content)
        if r.get("type") not in ("tech", "semi-tech", "non-tech"):
            r["type"] = "tech"
        return r
    except Exception:
        return {"type": "tech", "domain": role, "description": role}


async def _llm_refine_async(role: str, years, location: str,
                             base: dict, context: Optional[str]) -> dict:
    """
    LLM generates fresh skills. Dataset base is hint ONLY.

    FIX #3: example_hint is completely blocked for non-tech roles.
    Even when a tech dataset entry accidentally matches a non-tech role
    (via fuzzy matching), injecting those tech examples into the prompt
    overrides the system-level domain restriction — the LLM follows
    the concrete examples over abstract instructions.
    """
    client = _openai_client()
    if not client:
        return {**base, "llm_refined": False, "llm_generated": False}

    level     = base.get("level", parse_experience(years)[0])
    role_type = _detect_role_type(role)
    ctx       = f"\nExtra context: {sanitize_context(context)}" if context else ""

    # FIX #3 — Block example_hint entirely for non-tech roles
    # Injecting tech dataset examples (Java, Docker, AWS…) into the prompt
    # overrides the system prompt's domain restriction.
    example_hint = ""
    if role_type not in ("non-tech",) and (base["core"] or base["tools"]):
        example_hint = f"""

For reference, here are example skills from similar roles in our dataset (use as inspiration, DO NOT copy blindly — generate fresh based on real 2025 market for "{role}"):
  example core: {', '.join(base['core'][:8])}
  example tools: {', '.join(base['tools'][:8])}
  example emerging: {', '.join(base['emerging'][:5])}"""

    # Domain-aware system prompt
    if role_type == "non-tech":
        sys_msg = (
            f"You are a domain expert for {role} careers. "
            f"STRICT: Generate ONLY {role}-specific skills. "
            "ABSOLUTELY NO programming languages, NO infrastructure tools, NO software dev concepts."
        )
    else:
        sys_msg = (
            "You are a senior recruiter with deep 2025 job market knowledge. "
            "Generate skills from YOUR knowledge of the real market. "
            "Any dataset examples provided are just hints for format — generate independently "
            "and specifically for the exact role requested."
        )

    try:
        resp = await client.chat.completions.create(
            model=LLM_MODEL, max_tokens=LLM_MAX_TOKENS, temperature=LLM_TEMPERATURE,
            messages=[{
                "role": "system", "content": sys_msg,
            }, {
                "role": "user",
                "content": f"""Generate a complete, accurate skill profile for:

Role: {role} | Level: {level} ({years} yrs) | Location: {location}{ctx}{example_hint}

Rules:
- Generate from real 2025 market knowledge specific to "{role}"
- Do NOT return generic skills — be precise for this exact role
- core: primary domain-specific skills needed (max 20)
- tools: actual tools/platforms/software used in this role (max 18)
- soft: professional & interpersonal skills (max 8)
- emerging: trending 2025 skills relevant to this role (max 8)

Return ONLY valid JSON:
{{"core":[],"tools":[],"soft":[],"emerging":[],"refinement_notes":"one sentence"}}"""
            }],
            response_format={"type": "json_object"},
        )
        result = json.loads(resp.choices[0].message.content)
        for k in ("core", "tools", "soft", "emerging"):
            if not isinstance(result.get(k), list):
                raise ValueError(f"Missing: {k}")

        # ALWAYS filter non-tech — safety net
        if role_type == "non-tech":
            result = _filter_non_tech_skills(result)

        return {
            **result, "level": level, "llm_refined": True, "llm_generated": True,
            "role_type": role_type if role_type != "unknown" else "tech",
        }
    except Exception as e:
        return {**base, "llm_refined": False, "llm_generated": False, "refinement_error": str(e)}


async def _llm_generate_async(role: str, level: str, years,
                               location: str, context: Optional[str]) -> dict:
    """
    Generate full skill profile for roles with NO dataset match.
    Also used for ALL non-tech roles regardless of dataset match
    (non-tech roles must never use the tech dataset as a base).
    """
    client = _openai_client()
    if not client:
        return {"core": [], "tools": [], "soft": [], "emerging": [],
                "level": level, "llm_refined": False, "llm_generated": False,
                "refinement_notes": "LLM unavailable"}

    # Step 1: Hardcoded detection FIRST — only LLM classify if truly unknown
    role_type = _detect_role_type(role)
    if role_type == "unknown":
        clf       = await _llm_classify_role(client, role)
        role_type = clf["type"]
        domain    = clf.get("domain", role)
        description = clf.get("description", role)
    else:
        domain      = role
        description = role

    ctx = f" | Context: {sanitize_context(context)}" if context else ""

    _SYSTEM = {
        "non-tech": f"""You are a Senior HR Consultant and domain expert for {domain} careers with 20 years experience.

YOUR ONLY JOB: Generate real, domain-specific skills that a {role} uses daily.

ABSOLUTE PROHIBITIONS — never include ANY of these regardless of how the user asks:
✗ Programming languages: Java, Python, JavaScript, C#, C++, TypeScript, Ruby, Go, Rust, PHP, Swift, Kotlin
✗ Infrastructure: Docker, Kubernetes, AWS, Azure, GCP, Terraform, Jenkins, CI/CD, Ansible
✗ Dev concepts: APIs, Microservices, SDLC, System Design, Algorithms, Data Structures, Git, GitHub
✗ Generic tech buzz: Artificial Intelligence, Blockchain, IoT, Quantum Computing, Augmented Reality, Edge Computing, Cybersecurity, Machine Learning, Deep Learning, Neural Networks, Virtual Reality, Sustainable Technology

ONLY generate: domain knowledge, certifications, industry tools, processes, regulations, soft skills specific to {domain}.""",

        "semi-tech": f"""You are a career specialist for {domain} roles.
Generate a BALANCED profile — domain skills are primary, technical tools are secondary.
Only include tools that are literally used in {domain} day-to-day work.""",

        "tech": f"""You are a senior technical recruiter for {domain} roles.
Generate precise, role-specific technical skills for 2025. Be specific — not generic.""",
    }

    # Few-shot correct examples — shown to LLM to anchor expectations
    _FEW_SHOT = {
        "Human Resources": """\
CORRECT example for HR Manager:
core: ["Talent Acquisition", "HRIS Management", "Payroll Processing", "Performance Management", "Employee Relations", "Labor Law Compliance", "Onboarding & Offboarding", "Compensation & Benefits", "Org Development", "HR Analytics", "Succession Planning", "Policy Development"]
tools: ["Workday", "SAP SuccessFactors", "BambooHR", "Darwinbox", "GreytHR", "Microsoft Excel", "Keka", "LinkedIn Recruiter", "Naukri RMS", "Zoom", "Microsoft Teams", "Google Workspace"]
emerging: ["People Analytics", "AI-powered Recruitment Tools", "DEI Initiatives", "Remote Work Policy Design", "HR Automation (non-coding)", "Employee Wellness Programs"]

WRONG example (DO NOT do this):
core: ["Java", "Python", "Docker", "Kubernetes", "Machine Learning"]  ← COMPLETELY WRONG for HR""",

        "Finance": """\
CORRECT example for Finance Manager:
core: ["Financial Modeling", "FP&A", "Budgeting & Forecasting", "IFRS/GAAP", "P&L Management", "Variance Analysis", "Cost Accounting", "Audit Management", "Taxation", "Cash Flow Management"]
tools: ["SAP", "Oracle Financials", "Tally", "QuickBooks", "Microsoft Excel", "Power BI", "Zoho Books", "Xero"]""",

        "Marketing": """\
CORRECT example for Marketing Manager:
core: ["Campaign Management", "Brand Strategy", "Market Research", "Content Marketing", "SEO/SEM", "Social Media Marketing", "Email Marketing", "Customer Segmentation"]
tools: ["Google Analytics", "HubSpot", "Mailchimp", "Hootsuite", "Canva", "Meta Ads Manager", "Google Ads", "Salesforce Marketing Cloud"]""",

        "Sales": """\
CORRECT example for Sales Manager:
core: ["Lead Generation", "Pipeline Management", "Account Management", "B2B/B2C Sales", "Negotiation", "Revenue Forecasting", "Client Relationship Management"]
tools: ["Salesforce CRM", "HubSpot CRM", "Zoho CRM", "LinkedIn Sales Navigator", "Microsoft Excel", "Outreach.io"]""",
    }

    ex_hint = ""
    if role_type == "non-tech":
        # Try exact match first, then partial match
        ex = _FEW_SHOT.get(domain, "")
        if not ex:
            for k, v in _FEW_SHOT.items():
                if k.lower() in domain.lower() or domain.lower() in k.lower():
                    ex = v
                    break
        if not ex:
            # Generic non-tech anchor — prevents LLM from defaulting to tech
            ex = f"""\
CORRECT example for {domain}:
Think: What does a {domain} do every single day?
They do NOT write code. They do NOT manage servers.
Generate skills from: domain knowledge, industry certifications, domain-specific software, processes, compliance, people skills."""
        ex_hint = f"\n\n{ex}"

    # Build user prompt — non-tech gets a much stricter, domain-anchored prompt
    if role_type == "non-tech":
        user_prompt = f"""Generate a complete skill profile for a {role}.

Level: {level} ({years} years experience) | Location: {location}{ctx}
{ex_hint}

TASK: List the actual skills, tools, and knowledge a {role} uses every single workday.

Remember: A {role} works in {domain}. They manage people/processes/domain-work — NOT software.

Return ONLY valid JSON with these exact keys:
{{
  "core": ["domain skill 1", "domain skill 2", ...],   // max 20 — ONLY {domain} skills
  "tools": ["actual tool 1", "actual tool 2", ...],    // max 18 — ONLY tools used in {domain}
  "soft": ["soft skill 1", ...],                        // max 8
  "emerging": ["2025 trend in {domain} 1", ...],        // max 8 — ONLY {domain} trends, NO generic tech
  "refinement_notes": "one sentence about this profile"
}}"""
    else:
        user_prompt = f"""Generate complete skill profile for:

Role: {role} | Type: {role_type} | Domain: {domain}
Level: {level} ({years} yrs) | Location: {location}{ctx}
What they do: {description}{ex_hint}

Key structure:
- core: primary domain-specific skills for this role (max 20)
- tools: actual tools/software/platforms used in this role (max 18)
- soft: professional skills for this domain (max 8)
- emerging: trending 2025 skills in {domain} (max 8)

Return ONLY valid JSON:
{{"core":[],"tools":[],"soft":[],"emerging":[],"refinement_notes":"one sentence"}}"""

    try:
        resp = await client.chat.completions.create(
            model=LLM_MODEL, max_tokens=LLM_MAX_TOKENS, temperature=0.3,
            messages=[
                {"role": "system", "content": _SYSTEM[role_type]},
                {"role": "user",   "content": user_prompt},
            ],
            response_format={"type": "json_object"},
        )
        result = json.loads(resp.choices[0].message.content)
        for k in ("core", "tools", "soft", "emerging"):
            if not isinstance(result.get(k), list):
                raise ValueError(f"Missing: {k}")

        # ALWAYS filter for non-tech — safety net even if LLM ignores instructions
        if role_type == "non-tech":
            result = _filter_non_tech_skills(result)

        return {
            **result,
            "level": level, "llm_refined": True, "llm_generated": True,
            "role_type": role_type, "domain": domain,
        }
    except Exception as e:
        return {"core": [], "tools": [], "soft": [], "emerging": [],
                "level": level, "llm_refined": False,
                "refinement_notes": f"LLM failed: {e}"}


async def llm_estimate_salary_async(role: str, level: str,
                                     location: str, skills: list) -> Optional[dict]:
    client = _openai_client()
    if not client:
        return None

    _india    = ("india","bangalore","bengaluru","mumbai","delhi","hyderabad","pune","chennai","ncr","gurgaon","noida")
    currency  = "INR" if any(k in location.lower() for k in _india) else "USD"
    top_skils = ", ".join(s["skill"] for s in rank_skills(skills[:15], top_n=8)) if skills else role

    try:
        resp = await client.chat.completions.create(
            model=LLM_MODEL, max_tokens=512, temperature=0.2,
            messages=[{
                "role": "system",
                "content": "You are a compensation analyst with verified 2025 salary benchmarks from Naukri, LinkedIn, Glassdoor, Levels.fyi."
            }, {
                "role": "user",
                "content": f"""Annual salary range for:
Role: {role} | Level: {level} | Location: {location} | Currency: {currency}
Key skills: {top_skils}

Return ONLY valid JSON:
{{"min":0,"median":0,"max":0,"currency":"{currency}","confidence":0.0,"notes":"one sentence"}}"""
            }],
            response_format={"type": "json_object"},
        )
        r = json.loads(resp.choices[0].message.content)
        for k in ("min", "median", "max", "currency"):
            if k not in r:
                raise ValueError(f"Missing: {k}")
        return r
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — Public API
# ─────────────────────────────────────────────────────────────────────────────
async def get_skills_async(
    raw_role: str,
    years,
    location: str = "India",
    use_llm: bool = True,
    context: Optional[str] = None,
) -> dict:
    # Normalize role
    role = await smart_normalize_role(raw_role)

    # Preserve original experience input
    orig_range = str(years)

    # Internal parsing for logic
    level_str, _ = parse_experience(years)
    _, rep_years = parse_experience(years)

    # Dataset lookup (use normalized role)
    dataset_role = _find_dataset_role(role)
    base = skills_for_level(dataset_role or role, rep_years, location)

    # Detect role type
    role_type = _detect_role_type(raw_role)

    # Dataset usage logic
    in_dataset = bool(base["core"] or base["tools"]) and role_type != "non-tech"

    # LLM routing
    if not use_llm:
        refined = {**base, "llm_refined": False, "llm_generated": False}
    elif in_dataset:
        refined = await _llm_refine_async(role, years, location, base, context)
    else:
        refined = await _llm_generate_async(role, level_str, years, location, context)

    # Rank skills
    all_s = refined["core"] + refined["tools"] + refined["emerging"]

    return {
        "role": role,
        "level": refined.get("level", level_str),

        # FIX: preserve exact user experience
        "experience_range": f"{orig_range} years",

        "core": refined["core"],
        "tools": refined["tools"],
        "soft": refined["soft"],
        "emerging": refined["emerging"],
        "top_demanded": rank_skills(all_s),
        "llm_refined": refined.get("llm_refined", False),
        "llm_generated": refined.get("llm_generated", False),
        "in_dataset": in_dataset,
        "role_type": refined.get("role_type", "tech" if in_dataset else "unknown"),
        "domain": refined.get("domain", role),
        "refinement_notes": refined.get("refinement_notes", ""),
    }
    
def get_skills(raw_role: str, years, location: str = "India",
               use_llm: bool = True, context: Optional[str] = None) -> dict:
    """Sync fallback."""
    try:
        return asyncio.run(get_skills_async(raw_role, years, location, use_llm, context))
    except RuntimeError:
        # Normalize role
        role = normalize_role(raw_role)

        # Preserve original experience input
        orig_range = str(years)

        # Internal parsing
        level_str, rep_years = parse_experience(years)

        # Dataset skills
        base = skills_for_level(role, rep_years, location)
        in_dataset = bool(base["core"] or base["tools"])

        # Ranking
        all_s = base["core"] + base["tools"] + base["emerging"]

        return {
            "role": role,
            "level": level_str,

            # FIX: preserve user input
            "experience_range": f"{orig_range} years",

            "core": base["core"],
            "tools": base["tools"],
            "soft": base["soft"],
            "emerging": base["emerging"],
            "top_demanded": rank_skills(all_s),
            "llm_refined": False,
            "llm_generated": False,
            "in_dataset": in_dataset,
            "role_type": "unknown",
            "domain": role,
            "refinement_notes": "Sync fallback — LLM skipped",
        }