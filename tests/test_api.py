from __future__ import annotations

import io
import json
import shutil
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from ritmagula.api import create_app
from ritmagula.food_api import create_food_app
from ritmagula.schemas import (
    FoodAnalyzeResponse,
    FoodCandidate,
    FoodQuality,
    NumericInterval,
    NutritionPrediction,
)
from ritmagula.risk_engine_v2 import RiskArtifactError, RiskEngineV2

from conftest import request_payload


ROOT = Path(__file__).resolve().parents[1]


def risk_v2_payload(day_count: int = 14) -> dict:
    start = date(2026, 7, 1)
    days = []
    for index in range(day_count):
        days.append(
            {
                "date": (start + timedelta(days=index)).isoformat(),
                "hourly_mims": [float(8 + ((hour + index) % 10)) for hour in range(24)],
                "wear_hours": 14,
                "steps": 6500,
                "meals": [
                    {
                        "time": "12:30:00",
                        "calories_kcal": 700,
                        "carbohydrate_g": 90,
                        "protein_g": 30,
                        "fat_g": 24,
                        "sugar_g": 12,
                        "fiber_g": 8,
                        "provenance": {
                            "source": "food_cv",
                            "confirmed_by_user": True,
                            "source_version": "test-contract",
                        },
                    }
                ],
            }
        )
    return {
        "profile": {
            "age_years": 44,
            "sex_at_birth": "female",
            "height_cm": 165,
            "weight_kg": 70,
            "family_history_diabetes": False,
            "hypertension": False,
        },
        "observation_window_days": 14,
        "days": days,
    }


def test_health_and_real_model_metadata() -> None:
    client = TestClient(create_app(ROOT / "artifacts" / "risk_v2"))
    health = client.get("/v2/health")
    assert health.status_code == 200
    assert health.json()["ready"] is True
    metadata = client.get("/v2/model")
    assert metadata.status_code == 200
    assert metadata.json()["clinical_use_allowed"] is False
    assert metadata.json()["selected_model"] in {
        "survey_weighted_lightgbm",
        "survey_weighted_two_stage_logistic_fallback",
    }


def test_v2_prediction_contract_and_no_store() -> None:
    client = TestClient(create_app(ROOT / "artifacts" / "risk_v2"))
    response = client.post("/v2/risk/predict", json=risk_v2_payload())
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert abs(sum(body["class_probabilities"].values()) - 1) < 1e-5
    assert body["clinical_use_allowed"] is False
    assert body["conformal_prediction_set"]
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-request-id"] == body["request_id"]


def test_v2_abstains_without_valid_window() -> None:
    client = TestClient(create_app(ROOT / "artifacts" / "risk_v2"))
    response = client.post("/v2/risk/predict", json=risk_v2_payload(3))
    assert response.status_code == 200
    assert response.json()["status"] == "abstained"
    assert "no_valid_seven_day_window" in response.json()["abstention_reasons"]


def test_v1_compatibility_endpoint_conservatively_abstains() -> None:
    client = TestClient(create_app(ROOT / "artifacts" / "risk_v2"))
    response = client.post("/v1/risk/predict", json=request_payload())
    assert response.status_code == 200
    assert response.json()["status"] == "insufficient_data"
    assert response.json()["model_mode"] == "v1_compatibility_abstention"


def test_unconfirmed_v2_meal_is_rejected() -> None:
    client = TestClient(create_app(ROOT / "artifacts" / "risk_v2"))
    payload = risk_v2_payload()
    payload["days"][0]["meals"][0]["provenance"]["confirmed_by_user"] = False
    response = client.post("/v2/risk/predict", json=payload)
    assert response.status_code == 422


class StubFoodEngine:
    metadata = {"model_versions": {"recognizer": "stub-test"}, "clinical_use_allowed": False}

    def analyze(self, decoded, plate_diameter_cm=None):
        return FoodAnalyzeResponse(
            request_id="00000000-0000-0000-0000-000000000001",
            status="partial",
            quality=decoded.quality,
            model_versions={"recognizer": "stub-test"},
            abstention_reasons=["nutrition_model_not_promoted"],
            warnings=["test stub"],
        )


class StubIntegratedFoodEngine(StubFoodEngine):
    def analyze(self, decoded, plate_diameter_cm=None):
        def interval(estimate: float, unit: str) -> NumericInterval:
            return NumericInterval(
                estimate=estimate,
                lower_90=estimate * 0.8,
                upper_90=estimate * 1.2,
                unit=unit,
            )

        return FoodAnalyzeResponse(
            request_id="00000000-0000-0000-0000-000000000002",
            status="ok",
            quality=decoded.quality,
            candidates=[FoodCandidate(label="gado_gado", probability=0.91)],
            unknown_food=False,
            nutrition=NutritionPrediction(
                mass=interval(350, "g"),
                calories=interval(520, "kcal"),
                carbohydrate=interval(58, "g"),
                protein=interval(21, "g"),
                fat=interval(22.7, "g"),
                atwater_calories=520.3,
                atwater_relative_error=0.0006,
                atwater_consistent=True,
            ),
            model_versions={"recognizer": "stub", "nutrition": "stub"},
        )


def _image_bytes(image_format: str = "JPEG") -> bytes:
    rng = np.random.default_rng(12)
    image = Image.fromarray(rng.integers(0, 255, size=(300, 400, 3), dtype=np.uint8))
    output = io.BytesIO()
    image.save(output, format=image_format)
    return output.getvalue()


def test_food_api_rejects_fake_mime_and_sets_no_store() -> None:
    client = TestClient(create_food_app(engine=StubFoodEngine()))
    invalid = client.post(
        "/v2/food/analyze",
        files={"image": ("meal.jpg", _image_bytes("PNG"), "image/jpeg")},
    )
    assert invalid.status_code == 422
    assert invalid.headers["cache-control"] == "no-store"


def test_food_api_contract_with_injected_engine() -> None:
    client = TestClient(create_food_app(engine=StubFoodEngine()))
    response = client.post(
        "/v2/food/analyze",
        files={"image": ("meal.jpg", _image_bytes(), "image/jpeg")},
        data={"plate_diameter_cm": "25"},
    )
    assert response.status_code == 200
    assert response.json()["clinical_use_allowed"] is False
    assert response.json()["requires_user_confirmation"] is True
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-request-id"] == response.json()["request_id"]


def test_food_api_enforces_10mb_upload_limit() -> None:
    client = TestClient(create_food_app(engine=StubFoodEngine()))
    response = client.post(
        "/v2/food/analyze",
        files={"image": ("oversize.jpg", b"0" * (10 * 1024 * 1024 + 1), "image/jpeg")},
    )
    assert response.status_code == 413
    assert response.headers["cache-control"] == "no-store"


def test_unpromoted_real_food_artifact_is_not_served() -> None:
    client = TestClient(create_food_app(ROOT / "artifacts" / "food"))
    health = client.get("/v2/health")
    assert health.status_code == 503
    assert health.json()["ready"] is False
    assert "no promoted" in health.json()["error"]


def test_api_key_protects_prediction(monkeypatch) -> None:
    monkeypatch.setenv("RITMAGULA_API_KEY", "unit-test-secret")
    client = TestClient(create_app(ROOT / "artifacts" / "risk_v2"))
    assert client.post("/v2/risk/predict", json=risk_v2_payload()).status_code == 401
    accepted = client.post(
        "/v2/risk/predict",
        json=risk_v2_payload(),
        headers={"X-API-Key": "unit-test-secret"},
    )
    assert accepted.status_code == 200


def test_corrupted_risk_artifact_is_rejected(tmp_path) -> None:
    source = ROOT / "artifacts" / "risk_v2"
    target = tmp_path / "risk"
    shutil.copytree(source, target)
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    model_path = target / manifest["files"]["ensemble"][0]["path"]
    model_path.write_bytes(model_path.read_bytes() + b"corruption")
    try:
        RiskEngineV2(target)
    except RiskArtifactError as exc:
        assert "corrupt" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("corrupt artifact was accepted")


def test_full_photo_confirmation_to_14_day_risk_flow() -> None:
    food_client = TestClient(create_food_app(engine=StubIntegratedFoodEngine()))
    analyzed = food_client.post(
        "/v2/food/analyze",
        files={"image": ("meal.jpg", _image_bytes(), "image/jpeg")},
        data={"plate_diameter_cm": "25"},
    )
    assert analyzed.status_code == 200
    food = analyzed.json()
    assert food["status"] == "ok" and food["requires_user_confirmation"] is True

    payload = risk_v2_payload()
    nutrition = food["nutrition"]
    for day in payload["days"]:
        day["meals"][0].update(
            {
                "calories_kcal": nutrition["calories"]["estimate"],
                "carbohydrate_g": nutrition["carbohydrate"]["estimate"],
                "protein_g": nutrition["protein"]["estimate"],
                "fat_g": nutrition["fat"]["estimate"],
                "provenance": {
                    "source": "food_cv",
                    "confirmed_by_user": True,
                    "source_version": food["model_versions"]["nutrition"],
                },
            }
        )
    risk_client = TestClient(create_app(ROOT / "artifacts" / "risk_v2"))
    predicted = risk_client.post("/v2/risk/predict", json=payload)
    assert predicted.status_code == 200
    assert predicted.json()["status"] == "ok"
    assert predicted.json()["clinical_use_allowed"] is False
