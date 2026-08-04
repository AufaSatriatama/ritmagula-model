"""Deployable food-CV API. Source images are decoded in memory and never logged."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Response, Security, UploadFile, status
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

from . import __version__
from .food_engine import FoodArtifactError, FoodEngine
from .food_quality import MAX_UPLOAD_BYTES, ImageQualityError, decode_and_assess
from .schemas import FoodAnalyzeResponse


def default_artifact_dir() -> Path:
    configured = os.getenv("RITMAGULA_FOOD_ARTIFACT_DIR")
    return Path(configured) if configured else Path(__file__).resolve().parents[2] / "artifacts" / "food"


def create_food_app(
    artifact_dir: str | Path | None = None,
    *,
    engine: FoodEngine | None = None,
) -> FastAPI:
    app = FastAPI(
        title="RitmaGula Food AI Service",
        version=__version__,
        description="Research-only food segmentation, recognition, and nutrition estimation.",
        redoc_url=None,
    )
    app.state.engine = engine
    app.state.model_error = None
    if engine is None:
        try:
            app.state.engine = FoodEngine(artifact_dir or default_artifact_dir())
        except FoodArtifactError as exc:
            app.state.model_error = str(exc)

    @app.middleware("http")
    async def privacy_headers(request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Request-ID"] = response.headers.get("X-Request-ID", request_id)
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def authorize(provided: str | None = Security(api_key_header)) -> None:
        expected = os.getenv("RITMAGULA_API_KEY", "")
        if expected and provided != expected:
            raise HTTPException(status_code=401, detail="invalid API key")

    def engine_or_503() -> FoodEngine:
        if app.state.engine is None:
            raise HTTPException(status_code=503, detail="food model artifact unavailable")
        return app.state.engine

    @app.exception_handler(ImageQualityError)
    async def image_error_handler(request, exc: ImageQualityError):
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "request_id": getattr(request.state, "request_id", str(uuid.uuid4())),
                "detail": str(exc),
                "clinical_use_allowed": False,
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/v2/health", tags=["operations"])
    def health(response: Response) -> dict[str, object]:
        ready = app.state.engine is not None
        if not ready:
            response.status_code = 503
        return {
            "request_id": str(uuid.uuid4()),
            "status": "healthy" if ready else "not_ready",
            "ready": ready,
            "service_version": __version__,
            "clinical_use_allowed": False,
            "model_versions": app.state.engine.metadata["model_versions"] if ready else {},
            "error": app.state.model_error,
        }

    @app.get("/v2/model", dependencies=[Depends(authorize)], tags=["operations"])
    def model_metadata(food_engine: FoodEngine = Depends(engine_or_503)) -> dict[str, object]:
        return {"request_id": str(uuid.uuid4()), **food_engine.metadata}

    @app.post(
        "/v2/food/analyze",
        response_model=FoodAnalyzeResponse,
        dependencies=[Depends(authorize)],
        tags=["food"],
    )
    async def analyze(
        response: Response,
        image: UploadFile = File(...),
        plate_diameter_cm: float | None = Form(default=None),
        food_engine: FoodEngine = Depends(engine_or_503),
    ) -> FoodAnalyzeResponse:
        if plate_diameter_cm is not None and not 10 <= plate_diameter_cm <= 60:
            raise HTTPException(status_code=422, detail="plate_diameter_cm must be in [10, 60]")
        payload = await image.read(MAX_UPLOAD_BYTES + 1)
        if len(payload) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="image exceeds the 10 MB upload limit")
        decoded = decode_and_assess(payload, image.content_type)
        result = food_engine.analyze(decoded, plate_diameter_cm)
        response.headers["X-Request-ID"] = result.request_id
        del payload
        return result

    return app


app = create_food_app()
