from __future__ import annotations

import hashlib
import io
import json
from datetime import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from ritmagula.food_api import create_food_app
from ritmagula.mvp_food import FoodMvpEstimator
from ritmagula.schemas import (
    ConfirmedMealTotal,
    FoodConfirmationRequest,
    FoodModifierInput,
)


ROOT = Path(__file__).resolve().parents[1]


def _image_bytes() -> bytes:
    rng = np.random.default_rng(20260809)
    image = Image.fromarray(rng.integers(0, 255, size=(360, 480, 3), dtype=np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def _request(**overrides) -> FoodConfirmationRequest:
    payload = {
        "analysis_request_id": "00000000-0000-0000-0000-000000000010",
        "selected_label": "gado-gado",
        "portion_preset": "medium",
        "servings": 1,
        "eaten_fraction": 1,
        "modifiers": {},
        "meal_time": time(12, 30),
        "confirmed_by_user": True,
    }
    payload.update(overrides)
    return FoodConfirmationRequest.model_validate(payload)


def test_mvp_catalog_covers_every_recognizer_class_and_records_real_source() -> None:
    estimator = FoodMvpEstimator()
    manifest = json.loads((ROOT / "artifacts" / "food" / "manifest.json").read_text(encoding="utf-8"))
    catalog = estimator.public_catalog()
    assert {item["label"] for item in catalog["foods"]} == set(manifest["classes"])
    assert catalog["catalog_version"] == "tkpi-assist-2020-1.0.0"
    assert catalog["clinical_use_allowed"] is False
    assert catalog["source"]["name"] == "Tabel Komposisi Pangan Indonesia 2020"
    raw_pdf = ROOT / "data" / "raw" / "tkpi" / "TKPI_2020.pdf"
    if raw_pdf.is_file():
        assert hashlib.sha256(raw_pdf.read_bytes()).hexdigest() == catalog["source"]["pdf_sha256"]


def test_exact_profile_calculation_modifier_and_journal_payload() -> None:
    estimator = FoodMvpEstimator()
    response = estimator.estimate(
        _request(modifiers=FoodModifierInput(added_sugar_teaspoons=1)),
        model_versions={"recognizer": "candidate", "segmenter": "candidate"},
    )
    # 300 g x 137 kcal/100 g plus one 16-kcal sugar teaspoon.
    assert response.nutrition.calories.estimate == pytest.approx(427.0)
    assert response.nutrition.calories.lower_90 < response.nutrition.calories.estimate
    assert response.nutrition.calories.upper_90 > response.nutrition.calories.estimate
    assert response.basis.exact_food_match is True
    assert response.journal_meal.provenance.confirmed_by_user is True
    ConfirmedMealTotal.model_validate(response.journal_meal.model_dump())


def test_user_measured_mass_narrows_portion_interval_and_analog_is_disclosed() -> None:
    estimator = FoodMvpEstimator()
    preset = estimator.estimate(
        _request(selected_label="rendang"),
        model_versions={},
    )
    measured = estimator.estimate(
        _request(
            selected_label="rendang",
            portion_preset="custom",
            portion_mass_g=150,
            modifiers={"coconut_milk_tablespoons": 1},
        ),
        model_versions={},
    )
    preset_width = preset.portion_mass.upper_90 - preset.portion_mass.lower_90
    measured_width = measured.portion_mass.upper_90 - measured.portion_mass.lower_90
    assert measured_width < preset_width
    assert measured.basis.portion_method == "user_measured"
    assert measured.basis.exact_food_match is False
    assert any("analog" in note.lower() for note in measured.basis.notes)
    assert measured.nutrition.calories.estimate > preset.nutrition.calories.estimate


def test_confirmation_cannot_be_forged_as_unconfirmed_or_custom_without_mass() -> None:
    with pytest.raises(ValidationError):
        _request(confirmed_by_user=False)
    with pytest.raises(ValidationError):
        _request(portion_preset="custom", portion_mass_g=None)


def test_real_mvp_api_photo_to_confirmation_flow(monkeypatch) -> None:
    monkeypatch.delenv("RITMAGULA_API_KEY", raising=False)
    client = TestClient(
        create_food_app(ROOT / "artifacts" / "food", mode="mvp_assist")
    )
    health = client.get("/v2/health")
    assert health.status_code == 200
    assert health.json()["ready"] is True
    assert health.json()["serving_mode"] == "mvp_assist"

    analyzed = client.post(
        "/v2/food/analyze",
        files={"image": ("meal.jpg", _image_bytes(), "image/jpeg")},
        data={"plate_diameter_cm": "25"},
    )
    assert analyzed.status_code == 200
    analysis = analyzed.json()
    assert analysis["status"] == "partial"
    assert analysis["usage_mode"] == "mvp_assist"
    assert analysis["evidence_grade"] == "experimental_assist"
    assert len(analysis["candidates"]) == 3
    assert analysis["portion_suggestions"]
    assert analysis["nutrition"] is None
    assert "user_confirmation_required" in analysis["abstention_reasons"]

    catalog = client.get("/v2/food/catalog")
    assert catalog.status_code == 200
    assert len(catalog.json()["foods"]) == 34

    confirmed = client.post(
        "/v2/food/confirm",
        json={
            "analysis_request_id": analysis["request_id"],
            "selected_label": analysis["candidates"][0]["label"],
            "portion_preset": "medium",
            "servings": 1,
            "eaten_fraction": 1,
            "modifiers": {},
            "meal_time": "12:30:00",
            "confirmed_by_user": True,
        },
    )
    assert confirmed.status_code == 200
    result = confirmed.json()
    assert result["status"] == "confirmed"
    assert result["journal_meal"]["provenance"]["confirmed_by_user"] is True
    assert result["nutrition"]["calories"]["lower_90"] <= result["nutrition"]["calories"]["estimate"]
    assert result["nutrition"]["calories"]["estimate"] <= result["nutrition"]["calories"]["upper_90"]
    assert confirmed.headers["cache-control"] == "no-store"

