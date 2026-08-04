"""Risk API v2 with a conservative one-version v1 compatibility adapter."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Response, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader

from . import __version__
from .features import assess_quality
from .risk_engine_v2 import RiskArtifactError, RiskEngineV2
from .schemas import QualityCheck, RiskRequest, RiskRequestV2, RiskResponse, RiskResponseV2


def default_model_path() -> Path:
    configured = os.getenv("RITMAGULA_RISK_ARTIFACT_DIR") or os.getenv("RITMAGULA_MODEL_PATH")
    return Path(configured) if configured else Path(__file__).resolve().parents[2] / "artifacts" / "risk_v2"


def create_app(
    model_path: str | Path | None = None,
    *,
    engine: RiskEngineV2 | None = None,
) -> FastAPI:
    app = FastAPI(
        title="RitmaGula AI Risk Service",
        version=__version__,
        description="Research-only 14-day multimodal dysglycemia screening; not a diagnostic device.",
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
    app.state.engine = engine
    app.state.model_error = None
    if engine is None:
        try:
            app.state.engine = RiskEngineV2(model_path or default_model_path())
        except RiskArtifactError as exc:
            app.state.model_error = str(exc)

    @app.middleware("http")
    async def privacy_headers(request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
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

    def engine_or_503() -> RiskEngineV2:
        if app.state.engine is None:
            raise HTTPException(status_code=503, detail="risk model artifact unavailable")
        return app.state.engine

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, object]:
        return {
            "request_id": str(uuid.uuid4()),
            "service": "RitmaGula AI Risk Service",
            "version": __version__,
            "clinical_use_allowed": False,
        }

    @app.get("/v2/health", tags=["operations"])
    @app.get("/v1/health", tags=["operations"])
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
    @app.get("/v1/model", dependencies=[Depends(authorize)], tags=["operations"])
    def model_metadata(risk_engine: RiskEngineV2 = Depends(engine_or_503)) -> dict[str, object]:
        return {"request_id": str(uuid.uuid4()), **risk_engine.metadata}

    @app.post(
        "/v2/risk/predict",
        response_model=RiskResponseV2,
        dependencies=[Depends(authorize)],
        tags=["screening-v2"],
    )
    def predict_v2(
        request: RiskRequestV2,
        response: Response,
        risk_engine: RiskEngineV2 = Depends(engine_or_503),
    ) -> RiskResponseV2:
        result = risk_engine.predict(request)
        response.headers["X-Request-ID"] = result.request_id
        response.headers["X-Model-Version"] = result.model_versions.get("risk", "unknown")
        return result

    @app.post(
        "/v1/risk/quality",
        response_model=QualityCheck,
        dependencies=[Depends(authorize)],
        tags=["compatibility-v1"],
    )
    def quality_v1(request: RiskRequest) -> QualityCheck:
        return assess_quality(request)

    @app.post(
        "/v1/risk/predict",
        response_model=RiskResponse,
        dependencies=[Depends(authorize)],
        tags=["compatibility-v1"],
        deprecated=True,
    )
    def predict_v1(
        request: RiskRequest,
        response: Response,
        risk_engine: RiskEngineV2 = Depends(engine_or_503),
    ) -> RiskResponse:
        # V1 lacks hourly MIMS and user-confirmed full nutrient provenance. Fabricating
        # those fields would be unsafe, so the adapter preserves the response schema
        # and explicitly abstains while clients migrate during this version.
        request_id = str(uuid.uuid4())
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Model-Version"] = risk_engine.metadata["model_versions"].get("risk", "unknown")
        return RiskResponse(
            request_id=request_id,
            status="insufficient_data",
            model_version=risk_engine.metadata["model_versions"].get("risk", "unknown"),
            model_mode="v1_compatibility_abstention",
            clinical_use_allowed=False,
            quality=assess_quality(request),
            recommendation="Migrasikan input ke /v2/risk/predict dengan aktivitas per jam dan total makan yang telah dikonfirmasi.",
            warnings=[
                "V1 dipertahankan satu versi tetapi tidak mengarang modalitas yang tidak tersedia.",
                "Hasil adalah skrining riset, bukan diagnosis.",
            ],
        )

    return app


app = create_app()
