# JD Intelligence Engine

AI-powered REST API that generates market-accurate skill profiles and salary benchmarks for any tech role — instantly.

---

## What it does

Give it a role, experience level, and location → get back structured skills, salary ranges (INR + USD), and market demand scores. Powered by a curated dataset + OpenAI for enrichment.

```json
POST /api/generate
{
  "role": "ML Engineer",
  "experience_years": "2-5",
  "location": "Bangalore"
}
```

```json
{
  "role": "Machine Learning Engineer",
  "level": "Mid",
  "experience_range": "2–5 years",
  "skills": {
    "core": ["python", "machine learning", "deep learning", "system-design", ...],
    "tools": ["pytorch", "tensorflow", "docker", "kubernetes", ...],
    "emerging": ["large language model", "agentic-ai", "RAG", ...],
    "top_demanded": [{ "skill": "large language model", "demand_score": 98 }, ...]
  },
  "salary": {
    "inr": { "min": 1814400, "median": 2851200, "max": 4536000 },
    "usd": { "min": 21700,   "median": 34100,   "max": 54300 },
    "formatted": "₹18.1L – ₹28.5L – ₹45.4L  [High 90%]"
  }
}
```

---

## Project Structure

```
jd-intelligence-engine/
├── src/
│   ├── main.py             # FastAPI app, CORS, middleware
│   ├── config.py           # All settings — LLM, salary bounds, defaults
│   ├── schemas.py          # Pydantic v2 request/response models
│   ├── data_loader.py      # JSON loader with O(1) index
│   ├── skill_engine.py     # Normalize, clean, score, LLM refine/generate
│   ├── salary_engine.py    # Salary calc, city multiplier, LLM estimate
│   ├── jd_generator.py     # JD generation (off by default, future use)
│   └── api/
│       └── routes.py       # POST /generate, GET /health, GET /roles
├── data/
│   └── skills_final.json   # 48 profiles — 10 roles × 3 levels × 2 locations
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── requirements.txt
└── .env
```

---

## Quick Start

### Option 1 — Docker (recommended)

```bash
# 1. Clone the repo
git clone https://github.com/your-org/jd-intelligence-engine.git
cd jd-intelligence-engine

# 2. Set your OpenAI key
echo 'OPENAI_API_KEY="sk-proj-xxxx"' > .env

# 3. Build and run
docker compose up --build
```

API live at `http://localhost:8000`

---

### Option 2 — Local

```bash
# 1. Create virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set your OpenAI key
echo 'OPENAI_API_KEY="sk-proj-xxxx"' > .env

# 4. Start server
uvicorn src.main:app --reload
```

---

## API Reference

### `POST /api/generate`

| Field | Required | Default | Accepted Values |
|---|---|---|---|
| `role` | ✅ | — | Any role name or alias |
| `experience_years` | ❌ | `"0-1"` | `3`, `"2-5"`, `"5+"`, `""` |
| `location` | ❌ | `"India"` | `"Bangalore"`, `"United States"`, etc. |
| `currency` | ❌ | `"INR"` | `INR`, `USD`, `EUR`, `GBP`, `AED`, `SGD` |
| `use_llm` | ❌ | `true` | `true` / `false` |
| `context` | ❌ | `null` | `"fintech startup"` |

**Empty strings** for optional fields automatically use defaults.

**Response always includes both INR and USD** regardless of requested currency.

---

### `GET /api/health`

```json
{ "status": "ok", "roles_loaded": 10, "llm_enabled": true }
```

### `GET /api/roles`

```json
{ "roles": ["Backend Developer", "Data Analyst", ...] }
```

### Interactive Docs

- Swagger UI → `http://localhost:8000/docs`
- ReDoc → `http://localhost:8000/redoc`

---

## Sample Requests

**Minimum — role only:**
```json
{ "role": "ML Engineer" }
```

**Full request:**
```json
{
  "role": "ML Engineer",
  "experience_years": "2-5",
  "location": "Bangalore",
  "use_llm": true,
  "context": "fintech startup"
}
```

**US location (auto USD):**
```json
{
  "role": "Software Engineer",
  "experience_years": "5+",
  "location": "United States"
}
```

**Unknown role — LLM generates:**
```json
{
  "role": "UX Researcher",
  "experience_years": "2-5",
  "use_llm": true
}
```

**Fast mode (no LLM, dataset only):**
```json
{
  "role": "DevOps Engineer",
  "experience_years": "2-5",
  "use_llm": false
}
```

---

## Dataset

| Property | Value |
|---|---|
| Total profiles | 48 |
| Roles | 10 (Full Stack, Frontend, Backend, Data Scientist, ML Engineer, DevOps, Data Analyst, Mobile App, Software Engineer, Project Manager) |
| Levels | Junior (0–2 yrs), Mid (2–5 yrs), Senior (5+ yrs) |
| Locations | India, United States |
| Skills per profile | 40–80 across core / tools / soft / emerging |

**Unknown roles** (not in dataset) are handled by OpenAI — full skill profile generated from market knowledge, salary estimated and clamped to configured bounds.

---

## How It Works

```
Input
  ↓
Role normalize     →  "Sr DevOps Engg" → "DevOps Engineer"
  ↓
Experience parse   →  "2-5" → (Mid, 3 yrs)
  ↓
Dataset lookup     →  O(1) index check
  ↓
  ├─ Known role    →  LLM refines dataset skills  ─┐
  └─ Unknown role  →  LLM generates full profile  ─┤
                                                    ↓
                        Skills LLM + Salary LLM run in parallel
                                                    ↓
Salary bounds clamp  →  LLM salary validated
  ↓
Response           →  skills + salary (INR + USD) + demand scores
```

**Performance:**

| Operation | Time |
|---|---|
| No LLM (dataset only) | ~3–5ms |
| With LLM (parallel async) | ~7–10s |

---

## Configuration

All tuneable settings live in `src/config.py`:

```python
LLM_MODEL      = "gpt-4o-mini"
LLM_TEMPERATURE = 0.3

# Salary bounds for LLM-generated (unknown) roles
SALARY_BOUNDS = {
    "Junior": (200_000,  1_500_000,   3_000,   60_000),
    "Mid":    (500_000,  5_000_000,   8_000,  180_000),
    "Senior": (1_000_000, 15_000_000, 15_000,  400_000),
}
# Format: (INR min, INR max, USD min, USD max)
```

---

## Response Flags

| Flag | Meaning |
|---|---|
| `in_dataset: true` | Role found in dataset |
| `in_dataset: false` | Unknown role — LLM generated |
| `llm_refined: true` | LLM enriched dataset skills |
| `llm_generated: true` | Full profile created by LLM |
| `skill_premium: true` | +8% salary — 3+ high-demand skills detected |
| `confidence_label` | High / Medium / Low salary reliability |

---

## Requirements

- Python 3.11+
- OpenAI API key (`gpt-4o-mini`)
- Docker (optional)

```
fastapi==0.115.0
uvicorn[standard]==0.30.6
pydantic==2.9.2
openai==1.51.0
python-dotenv==1.0.1
```

---

  