from __future__ import annotations

from pathlib import Path

from ritmagula.engine import RiskEngine
from ritmagula.schemas import RiskRequest

from conftest import request_payload


ROOT = Path(__file__).resolve().parents[1]


def test_engine_scores_sufficient_data(complete_request: RiskRequest) -> None:
    engine = RiskEngine.from_path(ROOT / "artifacts" / "model.json")
    response = engine.predict(complete_request)
    assert response.status == "ok"
    assert response.risk_probability is not None
    assert 0 <= response.risk_probability <= 1
    assert response.risk_level in {"lebih_rendah", "meningkat", "tinggi"}
    assert response.clinical_use_allowed is False
    assert any("bukan diagnosis" in warning for warning in response.warnings)


def test_engine_never_scores_insufficient_data() -> None:
    engine = RiskEngine.from_path(ROOT / "artifacts" / "model.json")
    request = RiskRequest.model_validate(request_payload(day_count=4))
    response = engine.predict(request)
    assert response.status == "insufficient_data"
    assert response.risk_probability is None
    assert response.risk_level is None
    assert response.main_risk_factors == []


def test_explanations_are_ranked(complete_request: RiskRequest) -> None:
    engine = RiskEngine.from_path(ROOT / "artifacts" / "model.json")
    response = engine.predict(complete_request)
    risk = [item.contribution_log_odds for item in response.main_risk_factors]
    protective = [item.contribution_log_odds for item in response.protective_factors]
    assert risk == sorted(risk, reverse=True)
    assert protective == sorted(protective)

