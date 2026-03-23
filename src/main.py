"""
main.py — FastAPI application entry point.
Run: uvicorn src.main:app --reload
"""

from __future__ import annotations
import sys
import time
from pathlib import Path
from contextlib import asynccontextmanager
from dotenv import load_dotenv

# ── Add src/ to path so all sibling modules resolve ──────────────────────────
_SRC = Path(__file__).parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

load_dotenv()

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from api.routes import router
from data_loader import available_roles


# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    roles = available_roles()
    print(f"[startup] {len(roles)} roles loaded: {roles}")
    yield
    print("[shutdown] bye")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "JD Intelligence Engine",
    description = "AI-powered Job Description generator with market salary & skill insights.",
    version     = "1.0.0",
    lifespan    = lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)


# ── Request timing middleware ─────────────────────────────────────────────────
@app.middleware("http")
async def add_timing(request: Request, call_next):
    t0       = time.perf_counter()
    response = await call_next(request)
    ms       = int((time.perf_counter() - t0) * 1000)
    response.headers["X-Response-Time-Ms"] = str(ms)
    return response


# ── Global error handler ──────────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_error(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"error": str(exc), "path": str(request.url)})


# ── Mount router ──────────────────────────────────────────────────────────────
app.include_router(router)