from __future__ import annotations

import logging
import os
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime
from threading import Lock
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# ── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)s  %(levelname)s  %(message)s",
)
logger = logging.getLogger(__name__)
_ANALYSIS_RATE_LIMIT = 30
_RATE_WINDOW_SECONDS = 60
_MAX_TRACKED_CLIENTS = 2_048
_analysis_windows: OrderedDict[str, List[float]] = OrderedDict()
_analysis_windows_lock = Lock()


def _check_analysis_rate_limit(client_ip: str) -> None:
    now = time.monotonic()
    with _analysis_windows_lock:
        timestamps = [
            timestamp
            for timestamp in _analysis_windows.get(client_ip, [])
            if now - timestamp < _RATE_WINDOW_SECONDS
        ]
        if len(timestamps) >= _ANALYSIS_RATE_LIMIT:
            raise HTTPException(status_code=429, detail="Analysis rate limit exceeded. Try again shortly.")

        timestamps.append(now)
        _analysis_windows[client_ip] = timestamps
        _analysis_windows.move_to_end(client_ip)
        while len(_analysis_windows) > _MAX_TRACKED_CLIENTS:
            _analysis_windows.popitem(last=False)


# ── Pydantic response models ─────────────────────────────────────────────────

class DSOutput(BaseModel):
    churn_probability: float
    risk_level: str
    drivers: List[str]
    confidence_score: Optional[float] = None
    percentile: Optional[float] = None
    interpretation: str
    score_notice: str


class AnalysisResponse(BaseModel):
    ds_output: DSOutput
    explanation: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SimulationResponse(BaseModel):
    before: float = Field(..., ge=0, le=1)
    after:  float = Field(..., ge=0, le=1)
    impact: float
    metadata: Dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str
    message: str
    timestamp: str
    components: Dict[str, str] = Field(default_factory=dict)


# ── App ──────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Churn Intelligence demo API starting")
    yield
    logger.info("Churn Intelligence demo API shutting down")


app = FastAPI(
    title="AI Customer Churn Intelligence API",
    version="2.0.0",
    description="Predict, explain, and act on customer churn risk.",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

_allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "https://ai-customer-churn-intelligence.streamlit.app,http://localhost:8501",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Lifecycle ────────────────────────────────────────────────────────────────

# ── Utility ──────────────────────────────────────────────────────────────────

def _validate(v1: float, v2: float, v3: float) -> None:
    """
    Validate the three input metrics and raise HTTPException 400 with a
    human-friendly message if anything is out of range.
    """
    from backend.core.validators import validate_inputs
    ok, msg = validate_inputs(v1, v2, v3)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/", tags=["Info"])
def root() -> Dict[str, Any]:
    return {
        "service":   "AI Customer Churn Intelligence API",
        "version":   "2.0.0",
        "status":    "demo",
        "endpoints": {"/health": "GET", "/analyze": "POST", "/simulate": "POST"},
        "timestamp": datetime.now().isoformat(),
    }


@app.api_route(
    "/health",
    methods=["GET", "HEAD"],
    response_model=HealthResponse,
    tags=["Monitoring"],
)

def health() -> HealthResponse:
    llm_status = "groq_configured" if os.getenv("GROQ_API_KEY") else "rule_based_fallback"
    return HealthResponse(
        status="healthy",
        message="API is reachable; scoring and explanation use demo behavior.",
        timestamp=datetime.now().isoformat(),
        components={
            "api":        "operational",
            "demo_scorer": "loaded_on_first_analysis",
            "explanation_service": llm_status,
        },
    )


@app.post("/analyze", response_model=AnalysisResponse, tags=["Analysis"])
def analyze(
    request: Request,
    v1: float = Query(default=50.0, ge=0, le=100),
    v2: float = Query(default=5.0, ge=0, le=15),
    v3: float = Query(default=25.0, ge=0, le=60),
) -> AnalysisResponse:
    """
    Full churn analysis for a single customer.

    - **v1**: Monthly usage hours (0 to 100)
    - **v2**: Support tickets per month (0 to 15)
    - **v3**: Customer tenure in months (0 to 60)
    """
    t0 = time.time()

    _check_analysis_rate_limit(request.client.host if request.client else "unknown")

    _validate(v1, v2, v3)

    from backend.core.validators import get_profile_insights
    insights = get_profile_insights(v1, v2, v3)
    logger.info("📋 Profile insights: %s", insights)

    try:
        from backend.services.orchestrator import run_analysis
        result = run_analysis([v1, v2, v3])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.error("❌ Analysis error: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Analysis could not be completed. Please try again later.",
        )

    elapsed_ms = round((time.time() - t0) * 1000, 1)

    return AnalysisResponse(
        ds_output=DSOutput(**result["ds_output"]),
        explanation=result["explanation"],
        metadata={
            "processing_time_ms": elapsed_ms,
            "api_version":        "2.0.0",
            "profile_insights":   insights,
            "timestamp":          datetime.now().isoformat(),
        },
    )


@app.post("/simulate", response_model=SimulationResponse, tags=["Analysis"])
def simulate(
    v1: float = Query(default=50.0, ge=0, le=100),
    v2: float = Query(default=5.0, ge=0, le=15),
    v3: float = Query(default=25.0, ge=0, le=60),
    change: float = Query(default=0.30, ge=-0.5, le=1.0),
) -> SimulationResponse:
    """
    What-if simulation: how does churn risk change if usage increases by `change`?

    - **change**: fractional change to apply to v1 (e.g. 0.30 = +30 %)
    """
    t0 = time.time()

    _validate(v1, v2, v3)

    adjusted_v1 = v1 * (1 + change)
    if not (0 <= adjusted_v1 <= 100):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Applying a {change*100:.0f}% change would push usage to {adjusted_v1:.1f}, "
                "which is outside [0 to 100]. Reduce the change amount."
            ),
        )

    try:
        from backend.services.ds_service import predict

        base = predict([v1, v2, v3])
        new  = predict([adjusted_v1, v2, v3])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.error("❌ Simulation error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Simulation could not be completed. Please try again later.")

    before_prob = float(base["churn_probability"])
    after_prob  = float(new["churn_probability"])
    impact      = round(after_prob - before_prob, 4)

    elapsed_ms  = round((time.time() - t0) * 1000, 1)
    reduction = round((before_prob - after_prob) / before_prob * 100, 1) if before_prob > 0 else 0.0

    return SimulationResponse(
        before=before_prob,
        after=after_prob,
        impact=impact,
        metadata={
            "processing_time_ms":    elapsed_ms,
            "change_applied":        f"{change*100:.1f}%",
            "adjusted_usage_hours":  round(adjusted_v1, 1),
            "relative_score_reduction_percent": reduction,
            "direction":             "score decreased" if impact < 0 else "score increased" if impact > 0 else "unchanged",
            "api_version":           "2.0.0",
        },
    )


# ── Exception handlers ───────────────────────────────────────────────────────

@app.exception_handler(HTTPException)
async def http_exc_handler(request: Request, exc: HTTPException) -> JSONResponse:
    logger.warning("HTTP %d at %s: %s", exc.status_code, request.url.path, exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error":      exc.detail,
            "status_code": exc.status_code,
            "timestamp":   datetime.now().isoformat(),
        },
    )


@app.exception_handler(Exception)
async def global_exc_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled exception at %s: %s", request.url.path, exc, exc_info=True)
    debug = os.getenv("DEBUG", "false").lower() == "true"
    return JSONResponse(
        status_code=500,
        content={
            "error":     "An unexpected error occurred.  Please try again.",
            "detail":    str(exc) if debug else "Contact support if this persists.",
            "timestamp": datetime.now().isoformat(),
        },
    )


# ── Dev entry point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    port  = int(os.environ.get("PORT", 8000))
    debug = os.getenv("DEBUG", "false").lower() == "true"
    uvicorn.run("backend.api.main:app", host="0.0.0.0", port=port, reload=debug)
