"""Risk API v2 with a conservative one-version v1 compatibility adapter."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from . import __version__
from .features import assess_quality
from .operations import install_operational_controls
from .release_control import ReleaseControlError, resolve_active_release
from .risk_engine_v2 import RiskArtifactError, RiskEngineV2
from .schemas import QualityCheck, RiskRequest, RiskRequestV2, RiskResponse, RiskResponseV2
from .security import SecurityGuard


def default_model_path() -> Path:
    configured = os.getenv("RITMAGULA_RISK_ARTIFACT_DIR") or os.getenv("RITMAGULA_MODEL_PATH")
    if configured:
        return Path(configured)
    project = Path(__file__).resolve().parents[2]
    if os.getenv("RITMAGULA_USE_RELEASE_REGISTRY", "").lower() in {"1", "true", "yes"}:
        try:
            return resolve_active_release(
                os.getenv("RITMAGULA_RELEASE_REGISTRY", project / "artifacts" / "release_registry.json"),
                project / "artifacts",
                "risk",
            )
        except ReleaseControlError as exc:
            raise RuntimeError("cannot resolve active risk release") from exc
    return project / "artifacts" / "risk_v2"


@lru_cache(maxsize=4)
def _cached_engine(artifact_dir: str) -> RiskEngineV2:
    """Reuse immutable ONNX sessions across app factories in the same worker."""
    return RiskEngineV2(artifact_dir)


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
        allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Request-ID"],
    )
    guard = SecurityGuard.from_env()
    metrics = install_operational_controls(
        app,
        service="risk-api",
        max_content_length=2 * 1024 * 1024,
        production=guard.settings.environment in {"staging", "production"},
    )
    app.state.security_guard = guard
    app.state.engine = engine
    app.state.model_error = None
    if engine is None:
        try:
            resolved = Path(model_path or default_model_path()).resolve()
            app.state.engine = _cached_engine(str(resolved))
        except RiskArtifactError as exc:
            app.state.model_error = str(exc)

    def engine_or_503() -> RiskEngineV2:
        if app.state.engine is None:
            raise HTTPException(status_code=503, detail="risk model artifact unavailable")
        return app.state.engine

    @app.get("/", include_in_schema=False)
    def root(request: Request) -> dict[str, object]:
        return {
            "request_id": request.state.request_id,
            "service": "RitmaGula AI Risk Service",
            "version": __version__,
            "clinical_use_allowed": False,
        }

    @app.get("/v2/health", tags=["operations"])
    @app.get("/v1/health", tags=["operations"])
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
            "model_versions": app.state.engine.metadata["model_versions"] if ready else {},
            "model_promoted": app.state.engine.metadata.get("promoted", False) if ready else False,
            "serving_mode": (
                "not_ready"
                if not ready
                else "promoted"
                if app.state.engine.metadata.get("promoted", False)
                else "research_fallback"
            ),
            "error": app.state.model_error,
        }

    @app.get("/v2/model", dependencies=[Depends(guard)], tags=["operations"])
    @app.get("/v1/model", dependencies=[Depends(guard)], tags=["operations"])
    def model_metadata(request: Request, risk_engine: RiskEngineV2 = Depends(engine_or_503)) -> dict[str, object]:
        return {"request_id": request.state.request_id, **risk_engine.metadata}

    @app.get("/v2/metrics", dependencies=[Depends(guard)], tags=["operations"])
    def service_metrics(request: Request) -> dict[str, object]:
        return {"request_id": request.state.request_id, **metrics.snapshot()}

    @app.post(
        "/v2/risk/predict",
        response_model=RiskResponseV2,
        dependencies=[Depends(guard)],
        tags=["screening-v2"],
    )
    def predict_v2(
        request: RiskRequestV2,
        response: Response,
        risk_engine: RiskEngineV2 = Depends(engine_or_503),
    ) -> RiskResponseV2:
        result = risk_engine.predict(request)
        metrics.event(f"risk.status:{result.status}")
        metrics.event(f"risk.prediction_set_size:{len(result.conformal_prediction_set)}")
        for quality in result.modality_quality:
            metrics.event(f"risk.window_usable:{str(quality.usable).lower()}")
        for reason in result.abstention_reasons:
            metrics.event(f"risk.abstention:{reason}")
        response.headers["X-Request-ID"] = result.request_id
        response.headers["X-Model-Version"] = result.model_versions.get("risk", "unknown")
        return result

    @app.post(
        "/v1/risk/quality",
        response_model=QualityCheck,
        dependencies=[Depends(guard)],
        tags=["compatibility-v1"],
    )
    def quality_v1(request: RiskRequest) -> QualityCheck:
        return assess_quality(request)

    @app.post(
        "/v1/risk/predict",
        response_model=RiskResponse,
        dependencies=[Depends(guard)],
        tags=["compatibility-v1"],
        deprecated=True,
    )
    def predict_v1(
        request: RiskRequest,
        http_request: Request,
        response: Response,
        risk_engine: RiskEngineV2 = Depends(engine_or_503),
    ) -> RiskResponse:
        # V1 lacks hourly MIMS and user-confirmed full nutrient provenance. Fabricating
        # those fields would be unsafe, so the adapter preserves the response schema
        # and explicitly abstains while clients migrate during this version.
        request_id = http_request.state.request_id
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
