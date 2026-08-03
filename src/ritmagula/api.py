from __future__ import annotations

import os
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Response, Security, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader

from . import __version__
from .engine import ModelArtifactError, RiskEngine
from .features import assess_quality
from .schemas import QualityCheck, RiskRequest, RiskResponse


def default_model_path() -> Path:
    configured = os.getenv("RITMAGULA_MODEL_PATH")
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parents[2] / "artifacts" / "model.json"


def create_app(model_path: str | Path | None = None) -> FastAPI:
    app = FastAPI(
        title="RitmaGula AI Risk Service",
        version=__version__,
        description=(
            "Research reference API for 14-day multimodal type 2 diabetes risk screening. "
            "Not a diagnostic medical device."
        ),
        docs_url="/docs",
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
        allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
    )

    artifact_path = Path(model_path) if model_path is not None else default_model_path()
    try:
        app.state.engine = RiskEngine.from_path(artifact_path)
        app.state.model_error = None
    except ModelArtifactError as exc:
        app.state.engine = None
        app.state.model_error = str(exc)

    api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def authorize(provided: str | None = Security(api_key_header)) -> None:
        expected = os.getenv("RITMAGULA_API_KEY", "")
        if expected and provided != expected:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid API key")

    def engine_or_503() -> RiskEngine:
        engine = app.state.engine
        if engine is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="model artifact unavailable",
            )
        return engine

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {
            "service": "RitmaGula AI Risk Service",
            "version": __version__,
            "documentation": "/docs",
        }

    @app.get("/v1/health", tags=["operations"])
    def health(response: Response) -> dict[str, object]:
        ready = app.state.engine is not None
        if not ready:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {
            "status": "healthy" if ready else "not_ready",
            "ready": ready,
            "service_version": __version__,
            "model_version": app.state.engine.metadata["model_version"] if ready else None,
            "error": app.state.model_error if not ready else None,
        }

    @app.get("/v1/model", tags=["operations"])
    def model_metadata(engine: RiskEngine = Depends(engine_or_503)) -> dict[str, object]:
        return engine.metadata

    @app.post(
        "/v1/risk/quality",
        response_model=QualityCheck,
        dependencies=[Depends(authorize)],
        tags=["screening"],
    )
    def quality(request: RiskRequest) -> QualityCheck:
        return assess_quality(request)

    @app.post(
        "/v1/risk/predict",
        response_model=RiskResponse,
        dependencies=[Depends(authorize)],
        tags=["screening"],
    )
    def predict(
        request: RiskRequest,
        response: Response,
        engine: RiskEngine = Depends(engine_or_503),
    ) -> RiskResponse:
        result = engine.predict(request)
        response.headers["X-Model-Version"] = result.model_version
        response.headers["X-Request-ID"] = result.request_id
        response.headers["Cache-Control"] = "no-store"
        return result

    return app


app = create_app()

