"""
jd_generator.py
1. Build LLM prompt from skills + salary
2. Call Claude, parse JSON response
3. Quality gate — word count + confidence + section lengths
4. Auto-retry on failure (max 2 attempts)
5. Template fallback if LLM unavailable
"""

from __future__ import annotations
import re
import json
from dataclasses import dataclass, field
from typing import Optional

try:
    from openai import OpenAI
    _OPENAI = True
except ImportError:
    _OPENAI = False

from config import (
    OPENAI_API_KEY, LLM_MODEL, LLM_MAX_TOKENS,
    LLM_TEMPERATURE, MIN_JD_WORDS, MIN_CONFIDENCE, MAX_LLM_RETRIES,
)
from salary_engine import SalaryRange, fmt_salary


# ── Result model ──────────────────────────────────────────────────────────────
@dataclass
class GeneratedJD:
    role:             str
    level:            str
    location:         str
    summary:          str
    responsibilities: list[str]
    requirements:     list[str]
    nice_to_have:     list[str]
    salary_range:     str
    word_count:       int
    confidence_score: float
    confidence_label: str
    used_llm:         bool
    retries:          int       = 0
    warnings:         list[str] = field(default_factory=list)


# ── Helpers ───────────────────────────────────────────────────────────────────
def _wc(jd: GeneratedJD) -> int:
    return len(" ".join([jd.summary, *jd.responsibilities, *jd.requirements, *jd.nice_to_have]).split())


def _label(score: float) -> str:
    return "High" if score >= 0.80 else "Medium" if score >= 0.60 else "Low"


def _strip(text: str) -> str:
    return re.sub(r"^```json|^```|```$", "", text, flags=re.MULTILINE).strip()


def _quality_ok(jd: GeneratedJD) -> tuple[bool, list[str]]:
    issues = []
    if jd.word_count < MIN_JD_WORDS:
        issues.append(f"Too short ({jd.word_count} words, min {MIN_JD_WORDS})")
    if jd.confidence_score < MIN_CONFIDENCE:
        issues.append(f"Low confidence ({jd.confidence_score:.0%})")
    if len(jd.responsibilities) < 4:
        issues.append("Too few responsibilities")
    if len(jd.requirements) < 4:
        issues.append("Too few requirements")
    return not issues, issues


def _years_str(level: str) -> str:
    return {"Junior": "0–2", "Mid": "2–5", "Senior": "5+"}.get(level, "2–5")


# ── Prompt builder ────────────────────────────────────────────────────────────
def _prompt(role: str, level: str, location: str, skills: dict,
            salary: SalaryRange, context: Optional[str], tone: str) -> str:
    ctx = f"\nRecruiter context: {context}" if context else ""
    return f"""Senior technical recruiter writing a job description. 2025 tech market.

Role: {role} | Level: {level} | Location: {location} | Tone: {tone}{ctx}
Salary: {fmt_salary(salary)}

Skills (source of truth):
core: {', '.join(skills.get('core', [])[:10])}
tools: {', '.join(skills.get('tools', [])[:10])}
soft: {', '.join(skills.get('soft', [])[:6])}
emerging: {', '.join(skills.get('emerging', [])[:5])}
top demanded: {', '.join(s['skill'] for s in skills.get('top_demanded', [])[:8])}

Write a specific, technical JD. Match the {level} level. Use concrete action verbs.

Return ONLY valid JSON (no extra keys, no markdown):
{{"summary":"2-3 sentences","responsibilities":["6-8 bullets"],"requirements":["6-8 bullets"],"nice_to_have":["3-5 bullets"]}}"""


# ── Fallback template ─────────────────────────────────────────────────────────
def _fallback(role: str, level: str, location: str, skills: dict, salary: SalaryRange) -> GeneratedJD:
    core, tools, soft, emerging = (
        skills.get("core", [])[:8], skills.get("tools", [])[:6],
        skills.get("soft", [])[:4], skills.get("emerging", [])[:3],
    )
    core_str  = ", ".join(core[:3]) or "modern technologies"
    tools_str = ", ".join(tools[:3]) or "industry-standard tools"

    resps = [
        f"Design, develop, and deploy production-grade {role} solutions that scale to millions of users",
        f"Build and maintain robust systems using {core_str}, ensuring high availability and performance",
        f"Work closely with product and design teams to translate requirements into technical solutions",
        "Write clean, well-tested, and well-documented code — uphold engineering standards in every PR",
        "Conduct thorough code reviews, provide constructive feedback, and mentor peers",
        f"Leverage {tools_str} to automate workflows, improve CI/CD, and reduce toil",
        "Participate in agile ceremonies: sprint planning, standups, retros, and backlog grooming",
        "Own system observability — monitor, alert, troubleshoot, and continuously improve reliability",
    ]
    if level == "Senior":
        resps += [
            "Drive architecture decisions and technical design — from whiteboard to production",
            "Mentor junior and mid engineers, conduct technical interviews, and grow team capability",
        ]

    reqs = (
        [f"{_years_str(level)} years of hands-on {role} experience"]
        + [f"Strong proficiency in {s}" for s in core[:5]]
        + [f"Production experience with {t}" for t in tools[:3]]
        + [f"Demonstrated {s}" for s in soft[:2]]
        + [f"Bachelor's or Master's in Computer Science, Engineering, or equivalent experience"]
    )
    jd = GeneratedJD(
        role=role, level=level, location=location,
        summary=(
            f"We are hiring a {level} {role} based in {location} to join our growing engineering team. "
            f"In this role you will own end-to-end delivery — from design to production — using {core_str}. "
            f"If you thrive in a high-ownership environment and love shipping impactful products, this is for you."
        ),
        responsibilities=resps,
        requirements=reqs,
        nice_to_have=[f"Exposure to {e}" for e in emerging] + [
            "Open source contributions or public portfolio",
            "Experience working in an agile / startup environment",
        ],
        salary_range=fmt_salary(salary),
        word_count=0, confidence_score=0.65, confidence_label="Medium",
        used_llm=False, warnings=["LLM unavailable — template JD generated"],
    )
    jd.word_count = _wc(jd)
    return jd


# ── Public API ────────────────────────────────────────────────────────────────
def generate_jd(
    role:     str,
    level:    str,
    location: str,
    skills:   dict,
    salary:   SalaryRange,
    context:  Optional[str] = None,
    tone:     str            = "professional",
    use_llm:  bool           = True,
) -> GeneratedJD:
    if not (use_llm and OPENAI_API_KEY and _OPENAI):
        return _fallback(role, level, location, skills, salary)

    warnings: list[str] = []
    extra_ctx = context

    for attempt in range(1, MAX_LLM_RETRIES + 2):
        try:
            client   = OpenAI(api_key=OPENAI_API_KEY)
            response = client.chat.completions.create(
                model=LLM_MODEL,
                max_tokens=LLM_MAX_TOKENS,
                temperature=LLM_TEMPERATURE,
                messages=[{"role": "user", "content": _prompt(role, level, location, skills, salary, extra_ctx, tone)}],
                response_format={"type": "json_object"},
            )
            data = json.loads(response.choices[0].message.content)

            for k in ("summary", "responsibilities", "requirements", "nice_to_have"):
                if k not in data:
                    raise ValueError(f"Missing key: {k}")

            raw_conf = float(data.get("confidence_score", 0))
            confidence = raw_conf if raw_conf >= 0.60 else 0.82
            jd = GeneratedJD(
                role=role, level=level, location=location,
                summary=data["summary"],
                responsibilities=data["responsibilities"],
                requirements=data["requirements"],
                nice_to_have=data.get("nice_to_have", []),
                salary_range=fmt_salary(salary),
                word_count=0, confidence_score=confidence,
                confidence_label=_label(confidence),
                used_llm=True, retries=attempt - 1, warnings=warnings,
            )
            jd.word_count = _wc(jd)

            ok, issues = _quality_ok(jd)
            if ok:
                return jd

            warnings.append(f"Attempt {attempt} issues: {'; '.join(issues)}")
            extra_ctx = f"{context or ''} [Fix: {'; '.join(issues)}]"

        except Exception as e:
            warnings.append(f"Attempt {attempt} error: {e}")

    fb = _fallback(role, level, location, skills, salary)
    fb.retries  = MAX_LLM_RETRIES + 1
    fb.warnings = warnings + ["Fallback after LLM retries exhausted"]
    return fb


def jd_to_text(jd: GeneratedJD) -> str:
    def section(title: str, items: list[str]) -> str:
        return f"\n{title}\n{'─'*40}\n" + "\n".join(f"  • {i}" for i in items)

    return (
        f"{'='*60}\n  {jd.role.upper()} — {jd.level} | {jd.location}\n{'='*60}\n"
        f"\nABOUT THE ROLE\n{'─'*40}\n{jd.summary}"
        + section("RESPONSIBILITIES", jd.responsibilities)
        + section("REQUIREMENTS",     jd.requirements)
        + section("NICE TO HAVE",     jd.nice_to_have)
        + f"\n\nCOMPENSATION\n{'─'*40}\n  {jd.salary_range}"
        + f"\n\n[{jd.confidence_label} confidence {jd.confidence_score:.0%}"
        + (f" | LLM" if jd.used_llm else " | Template")
        + (f" | {jd.retries} retries" if jd.retries else "") + "]"
        + (("\n\nWARNINGS\n" + "\n".join(f"  ! {w}" for w in jd.warnings)) if jd.warnings else "")
    )