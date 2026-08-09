"""Deployable food-CV API. Source images are decoded in memory and never logged."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from . import __version__
from .food_engine import FoodArtifactError, FoodEngine
from .food_quality import MAX_UPLOAD_BYTES, ImageQualityError, decode_and_assess
from .mvp_food import FoodProfileError
from .operations import install_operational_controls
from .release_control import ReleaseControlError, resolve_active_release
from .schemas import FoodAnalyzeResponse, FoodConfirmResponse, FoodConfirmationRequest
from .security import SecurityGuard


def default_artifact_dir() -> Path:
    project = Path(__file__).resolve().parents[2]
    if os.getenv("RITMAGULA_USE_RELEASE_REGISTRY", "").lower() in {"1", "true", "yes"}:
        try:
            return resolve_active_release(
                os.getenv("RITMAGULA_RELEASE_REGISTRY", project / "artifacts" / "release_registry.json"),
                project / "artifacts",
                "food",
            )
        except ReleaseControlError as exc:
            raise RuntimeError("cannot resolve active food release") from exc
    configured = os.getenv("RITMAGULA_FOOD_ARTIFACT_DIR")
    if configured:
        return Path(configured)
    return project / "artifacts" / "food"


@lru_cache(maxsize=4)
def _cached_engine(artifact_dir: str, mode: str) -> FoodEngine:
    return FoodEngine(artifact_dir, mode=mode)


def create_food_app(
    artifact_dir: str | Path | None = None,
    *,
    engine: FoodEngine | None = None,
    mode: str | None = None,
) -> FastAPI:
    serving_mode = mode or os.getenv("RITMAGULA_FOOD_MODE", "strict_research")
    app = FastAPI(
        title="RitmaGula Food AI Service",
        version=__version__,
        description="Research-only food segmentation, recognition, and nutrition estimation.",
        redoc_url=None,
    )
    origins = [
        item.strip()
        for item in os.getenv("RITMAGULA_ALLOWED_ORIGINS", "http://localhost:8080").split(",")
        if item.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Request-ID"],
    )
    guard = SecurityGuard.from_env()
    metrics = install_operational_controls(
        app,
        service="food-api",
        max_content_length=12 * 1024 * 1024,
        production=guard.settings.environment in {"staging", "production"},
    )
    app.state.security_guard = guard
    app.state.engine = engine
    app.state.model_error = None
    if engine is None:
        try:
            resolved = Path(artifact_dir or default_artifact_dir()).resolve()
            app.state.engine = _cached_engine(str(resolved), serving_mode)
        except FoodArtifactError as exc:
            app.state.model_error = str(exc)

    def engine_or_503() -> FoodEngine:
        if app.state.engine is None:
            raise HTTPException(status_code=503, detail="food model artifact unavailable")
        return app.state.engine

    @app.exception_handler(ImageQualityError)
    async def image_error_handler(request, exc: ImageQualityError):
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "request_id": getattr(request.state, "request_id", "unavailable"),
                "detail": str(exc),
                "clinical_use_allowed": False,
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.exception_handler(FoodProfileError)
    async def profile_error_handler(request, exc: FoodProfileError):
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "request_id": getattr(request.state, "request_id", "unavailable"),
                "detail": str(exc),
                "clinical_use_allowed": False,
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/v2/health", tags=["operations"])
    def health(request: Request, response: Response) -> dict[str, object]:
        ready = app.state.engine is not None
        if not ready:
            response.status_code = 503
        return {
            "request_id": request.state.request_id,
            "status": "healthy" if ready else "not_ready",
            "ready": ready,
            "service_version": __version__,
            "clinical_use_allowed": False,
            "serving_mode": app.state.engine.metadata["serving_mode"] if ready else serving_mode,
            "model_versions": app.state.engine.metadata["model_versions"] if ready else {},
            "error": app.state.model_error,
        }

    @app.get("/v2/model", dependencies=[Depends(guard)], tags=["operations"])
    def model_metadata(request: Request, food_engine: FoodEngine = Depends(engine_or_503)) -> dict[str, object]:
        return {"request_id": request.state.request_id, **food_engine.metadata}

    @app.get("/v2/metrics", dependencies=[Depends(guard)], tags=["operations"])
    def service_metrics(request: Request) -> dict[str, object]:
        return {"request_id": request.state.request_id, **metrics.snapshot()}

    @app.get("/v2/food/catalog", dependencies=[Depends(guard)], tags=["food"])
    def food_catalog(
        request: Request,
        food_engine: FoodEngine = Depends(engine_or_503),
    ) -> dict[str, object]:
        return {"request_id": request.state.request_id, **food_engine.mvp_catalog()}

    @app.post(
        "/v2/food/analyze",
        response_model=FoodAnalyzeResponse,
        dependencies=[Depends(guard)],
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
        metrics.event(f"food.status:{result.status}")
        metrics.event(f"food.unknown:{str(bool(result.unknown_food)).lower()}")
        for flag in result.quality.flags:
            metrics.event(f"food.quality:{flag}")
        for reason in result.abstention_reasons:
            metrics.event(f"food.abstention:{reason}")
        response.headers["X-Request-ID"] = result.request_id
        del payload
        return result

    @app.post(
        "/v2/food/confirm",
        response_model=FoodConfirmResponse,
        dependencies=[Depends(guard)],
        tags=["food"],
    )
    def confirm(
        request: FoodConfirmationRequest,
        response: Response,
        food_engine: FoodEngine = Depends(engine_or_503),
    ) -> FoodConfirmResponse:
        result = food_engine.confirm_mvp(request)
        metrics.event("food.confirmed:true")
        metrics.event(f"food.confirmed_label:{result.selected_label}")
        response.headers["X-Request-ID"] = result.request_id
        return result

    return app


app = create_food_app()
