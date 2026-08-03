from __future__ import annotations

import pytest

from ritmagula.features import FEATURE_NAMES, assess_quality, extract_features
from ritmagula.schemas import RiskRequest

from conftest import request_payload


def test_quality_gate_passes_complete_window(complete_request: RiskRequest) -> None:
    quality = assess_quality(complete_request)
    assert quality.passed is True
    assert quality.grade == "A"
    assert quality.activity_valid_days == 14
    assert quality.intake_complete_days == 14


def test_quality_gate_abstains_on_short_window() -> None:
    request = RiskRequest.model_validate(request_payload(day_count=5))
    quality = assess_quality(request)
    assert quality.passed is False
    assert quality.grade == "C"
    assert quality.required_actions


def test_feature_contract_is_stable(complete_request: RiskRequest) -> None:
    features = extract_features(complete_request)
    assert list(features) == FEATURE_NAMES
    assert features["bmi"] == pytest.approx(70 / 1.65**2)
    assert features["late_meal_ratio"] == 0
    assert features["sugary_drink_days_per_week"] == 7
    assert features["data_completeness"] == pytest.approx(1.0)


def test_duplicate_dates_are_rejected() -> None:
    payload = request_payload(day_count=2)
    payload["days"][1]["date"] = payload["days"][0]["date"]
    with pytest.raises(ValueError, match="at most one observation"):
        RiskRequest.model_validate(payload)

