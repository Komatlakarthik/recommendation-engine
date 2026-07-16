"""FastAPI application for the Dual-Stage Product Recommendation Engine.

Serves real-time recommendations through a REST API. The pipeline is fitted
at startup from CSV data on disk; if the data files are absent the server
starts in an *unfitted* state and returns 503 for recommendation requests
until the pipeline is trained.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import config
from core.pipeline_runner import PipelineRunner
from data.pipeline import load_interactions, load_item_metadata

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger("recommendation_engine.api")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)

# ---------------------------------------------------------------------------
# Pydantic response / request models
# ---------------------------------------------------------------------------


class RecommendationItem(BaseModel):
    """A single scored recommendation."""

    item_id: str | int
    score: float


class RecommendationResponse(BaseModel):
    """Payload returned for a single-user recommendation request."""

    user_id: str | int
    recommendations: list[RecommendationItem]
    count: int


class HealthResponse(BaseModel):
    """Service health information."""

    status: str
    model_fitted: bool
    n_users: int
    n_items: int


class ErrorResponse(BaseModel):
    """Error detail wrapper (used in OpenAPI schema)."""

    detail: str


# ---------------------------------------------------------------------------
# Lifespan — load data & fit pipeline on startup
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan handler.

    On startup the function attempts to load interaction and item-metadata
    CSVs from the paths defined in ``config``.  If both files are present
    the :class:`PipelineRunner` is fitted; otherwise the server starts in
    an unfitted state and logs a warning.
    """
    pipeline = PipelineRunner()

    interactions_path = config.INTERACTIONS_FILE
    metadata_path = config.ITEM_METADATA_FILE

    if os.path.isfile(interactions_path) and os.path.isfile(metadata_path):
        logger.info(
            "Loading data from %s and %s …", interactions_path, metadata_path
        )
        try:
            interactions_df = load_interactions(interactions_path)
            item_metadata_df = load_item_metadata(metadata_path)
            pipeline.fit(interactions_df, item_metadata_df)
            logger.info("Pipeline fitted successfully.")
        except Exception:
            logger.exception("Failed to fit pipeline during startup.")
    else:
        logger.warning(
            "Data files not found (%s, %s). "
            "Pipeline will remain unfitted — recommendation endpoints will "
            "return 503 until the pipeline is trained.",
            interactions_path,
            metadata_path,
        )

    app.state.pipeline = pipeline
    yield  # application runs here


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Dual-Stage Product Recommendation Engine",
    description=(
        "Two-stage recommendation pipeline: SVD-based candidate retrieval "
        "followed by gradient-boosted-tree ranking."
    ),
    version="1.0.0",
    lifespan=lifespan,
    responses={
        503: {"model": ErrorResponse, "description": "Pipeline not fitted"},
    },
)

# CORS — allow all origins during development; tighten for production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _get_pipeline() -> PipelineRunner:
    """Return the pipeline stored in app state."""
    return app.state.pipeline  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/", tags=["meta"])
async def root() -> dict:
    """Welcome message with link to interactive docs."""
    return {
        "message": "Dual-Stage Product Recommendation Engine",
        "docs": "/docs",
        "health": "/api/v1/health",
    }


@app.get(
    "/api/v1/health",
    response_model=HealthResponse,
    tags=["meta"],
)
async def health() -> HealthResponse:
    """Return service health and pipeline status."""
    pipeline = _get_pipeline()
    fitted = pipeline.is_fitted if hasattr(pipeline, "is_fitted") else False

    n_users = 0
    n_items = 0
    if fitted:
        if hasattr(pipeline, "n_users"):
            n_users = pipeline.n_users
        if hasattr(pipeline, "n_items"):
            n_items = pipeline.n_items

    return HealthResponse(
        status="healthy",
        model_fitted=fitted,
        n_users=n_users,
        n_items=n_items,
    )


@app.get(
    "/api/v1/recommend",
    response_model=RecommendationResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Unknown user"},
        503: {"model": ErrorResponse, "description": "Pipeline not fitted"},
    },
    tags=["recommendations"],
)
async def recommend(
    user_id: str | int = Query(..., description="User identifier"),
    top_k: int = Query(
        default=config.FINAL_TOP_K,
        ge=1,
        le=500,
        description="Number of recommendations to return",
    ),
    device_type: str = Query(
        default="desktop",
        description="Device type context (desktop, mobile, tablet)",
    ),
) -> RecommendationResponse:
    """Return ranked recommendations for a single user.

    The ``device_type`` parameter is forwarded to the ranking stage as a
    contextual feature.
    """
    pipeline = _get_pipeline()
    fitted = pipeline.is_fitted if hasattr(pipeline, "is_fitted") else False

    if not fitted:
        raise HTTPException(
            status_code=503,
            detail="Pipeline has not been fitted yet. Load data first.",
        )

    # Coerce user_id to int when it looks numeric (CSV user ids are ints)
    uid: str | int = user_id
    try:
        uid = int(user_id)
    except (ValueError, TypeError):
        pass

    try:
        recs = pipeline.recommend(user_id=uid, top_k=top_k, device_type=device_type)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    items = [RecommendationItem(item_id=r["item_id"], score=r["score"]) for r in recs]
    return RecommendationResponse(
        user_id=uid,
        recommendations=items,
        count=len(items),
    )


@app.get(
    "/api/v1/recommend/batch",
    response_model=dict[str, RecommendationResponse],
    responses={
        503: {"model": ErrorResponse, "description": "Pipeline not fitted"},
    },
    tags=["recommendations"],
)
async def recommend_batch(
    user_ids: str = Query(
        ..., description="Comma-separated list of user identifiers"
    ),
    top_k: int = Query(
        default=config.FINAL_TOP_K,
        ge=1,
        le=500,
        description="Number of recommendations per user",
    ),
) -> dict[str, RecommendationResponse]:
    """Return ranked recommendations for multiple users in one call.

    ``user_ids`` is a comma-separated string (e.g. ``1,2,3``).  Unknown
    users are silently skipped with an empty recommendation list.
    """
    pipeline = _get_pipeline()
    fitted = pipeline.is_fitted if hasattr(pipeline, "is_fitted") else False

    if not fitted:
        raise HTTPException(
            status_code=503,
            detail="Pipeline has not been fitted yet. Load data first.",
        )

    raw_ids = [uid.strip() for uid in user_ids.split(",") if uid.strip()]
    results: dict[str, RecommendationResponse] = {}

    for raw_uid in raw_ids:
        # Coerce to int when possible
        uid: str | int = raw_uid
        try:
            uid = int(raw_uid)
        except (ValueError, TypeError):
            pass

        try:
            recs = pipeline.recommend(user_id=uid, top_k=top_k, device_type="desktop")
            items = [
                RecommendationItem(item_id=r["item_id"], score=r["score"])
                for r in recs
            ]
        except ValueError:
            items = []

        results[str(uid)] = RecommendationResponse(
            user_id=uid,
            recommendations=items,
            count=len(items),
        )

    return results
