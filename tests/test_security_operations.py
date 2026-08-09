from __future__ import annotations

from datetime import datetime, timedelta, timezone
import uuid

import jwt
import pytest
from fastapi.testclient import TestClient

from ritmagula.api import create_app
from ritmagula.security import SecurityConfigurationError


def _clear_security(monkeypatch) -> None:
    for name in [
        "RITMAGULA_API_KEY",
        "RITMAGULA_API_KEY_FILE",
        "RITMAGULA_JWT_SECRET",
        "RITMAGULA_JWT_SECRET_FILE",
        "RITMAGULA_JWT_ISSUER",
        "RITMAGULA_JWT_AUDIENCE",
        "RITMAGULA_AUTH_MODE",
        "RITMAGULA_RATE_LIMIT_REQUESTS",
        "RITMAGULA_RATE_LIMIT_WINDOW_SECONDS",
    ]:
        monkeypatch.delenv(name, raising=False)


def test_production_rejects_missing_authentication(monkeypatch) -> None:
    _clear_security(monkeypatch)
    monkeypatch.setenv("RITMAGULA_ENV", "production")
    with pytest.raises(SecurityConfigurationError, match="authentication cannot be disabled"):
        create_app()


def test_jwt_authentication_validates_expiry_issuer_and_audience(monkeypatch) -> None:
    _clear_security(monkeypatch)
    secret = "jwt-unit-test-secret-that-is-at-least-32-bytes"
    monkeypatch.setenv("RITMAGULA_ENV", "test")
    monkeypatch.setenv("RITMAGULA_AUTH_MODE", "jwt")
    monkeypatch.setenv("RITMAGULA_JWT_SECRET", secret)
    monkeypatch.setenv("RITMAGULA_JWT_ISSUER", "ritmagula-test")
    monkeypatch.setenv("RITMAGULA_JWT_AUDIENCE", "ritmagula-mobile")
    client = TestClient(create_app())
    now = datetime.now(timezone.utc)
    token = jwt.encode(
        {
            "sub": "participant-opaque-id",
            "iat": now,
            "exp": now + timedelta(minutes=5),
            "iss": "ritmagula-test",
            "aud": "ritmagula-mobile",
        },
        secret,
        algorithm="HS256",
    )
    assert client.get("/v2/model").status_code == 401
    accepted = client.get("/v2/model", headers={"Authorization": f"Bearer {token}"})
    assert accepted.status_code == 200
    expired = jwt.encode(
        {
            "sub": "participant-opaque-id",
            "iat": now - timedelta(minutes=10),
            "exp": now - timedelta(minutes=5),
            "iss": "ritmagula-test",
            "aud": "ritmagula-mobile",
        },
        secret,
        algorithm="HS256",
    )
    assert client.get("/v2/model", headers={"Authorization": f"Bearer {expired}"}).status_code == 401


def test_rate_limit_and_aggregate_metrics_do_not_expose_payloads(monkeypatch) -> None:
    _clear_security(monkeypatch)
    monkeypatch.setenv("RITMAGULA_ENV", "test")
    monkeypatch.setenv("RITMAGULA_API_KEY", "rate-limit-test-key")
    monkeypatch.setenv("RITMAGULA_RATE_LIMIT_REQUESTS", "3")
    headers = {"X-API-Key": "rate-limit-test-key"}
    client = TestClient(create_app())
    assert client.get("/v2/model", headers=headers).status_code == 200
    metrics = client.get("/v2/metrics", headers=headers)
    assert metrics.status_code == 200
    text = metrics.text
    assert "participant-opaque-id" not in text
    assert "aggregate_only_no_payloads_or_identifiers" in text
    assert client.get("/v2/model", headers=headers).status_code == 200
    limited = client.get("/v2/model", headers=headers)
    assert limited.status_code == 429
    assert int(limited.headers["retry-after"]) >= 1
    # Liveness is deliberately outside the limiter.
    assert client.get("/v2/health").status_code == 200


def test_security_headers_request_id_sanitization_and_body_limit(monkeypatch) -> None:
    _clear_security(monkeypatch)
    monkeypatch.setenv("RITMAGULA_ENV", "production")
    monkeypatch.setenv("RITMAGULA_AUTH_MODE", "api_key")
    monkeypatch.setenv("RITMAGULA_API_KEY", "a-production-test-key-with-32-characters-minimum")
    client = TestClient(create_app())
    response = client.get("/v2/health", headers={"X-Request-ID": "x" * 100})
    uuid.UUID(response.headers["x-request-id"])
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-frame-options"] == "DENY"
    assert "max-age=" in response.headers["strict-transport-security"]
    oversized = client.post(
        "/v2/risk/predict",
        content=b"{}",
        headers={"Content-Length": str(3 * 1024 * 1024)},
    )
    assert oversized.status_code == 413
    assert oversized.headers["x-content-type-options"] == "nosniff"


def test_chunked_body_is_limited_without_content_length(monkeypatch) -> None:
    _clear_security(monkeypatch)
    monkeypatch.setenv("RITMAGULA_ENV", "test")
    client = TestClient(create_app())
    chunks = (b"x" * (1200 * 1024) for _ in range(2))
    response = client.post(
        "/v2/risk/predict",
        content=chunks,
        headers={"Transfer-Encoding": "chunked", "Content-Type": "application/json"},
    )
    assert response.status_code == 413
    assert response.headers["cache-control"] == "no-store"
