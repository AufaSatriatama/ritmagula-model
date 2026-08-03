from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from ritmagula.api import create_app

from conftest import request_payload


ROOT = Path(__file__).resolve().parents[1]


def test_health_and_metadata() -> None:
    client = TestClient(create_app(ROOT / "artifacts" / "model.json"))
    health = client.get("/v1/health")
    assert health.status_code == 200
    assert health.json()["ready"] is True
    metadata = client.get("/v1/model")
    assert metadata.status_code == 200
    assert metadata.json()["clinical_use_allowed"] is False


def test_prediction_contract_and_no_store_header() -> None:
    client = TestClient(create_app(ROOT / "artifacts" / "model.json"))
    response = client.post("/v1/risk/predict", json=request_payload())
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-model-version"] == body["model_version"]
    assert response.headers["x-request-id"] == body["request_id"]


def test_unknown_fields_are_rejected() -> None:
    client = TestClient(create_app(ROOT / "artifacts" / "model.json"))
    payload = request_payload()
    payload["profile"]["diagnosed_by_app"] = True
    response = client.post("/v1/risk/predict", json=payload)
    assert response.status_code == 422

