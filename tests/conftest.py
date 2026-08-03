from __future__ import annotations

from datetime import date, timedelta

import pytest

from ritmagula.schemas import RiskRequest


def request_payload(day_count: int = 14) -> dict:
    start = date(2026, 7, 1)
    days = []
    for index in range(day_count):
        days.append(
            {
                "date": (start + timedelta(days=index)).isoformat(),
                "wear_hours": 12.5,
                "steps": 6200 + 100 * index,
                "moderate_activity_minutes": 24,
                "sedentary_minutes": 520,
                "post_meal_activity_minutes": 12,
                "intake_log_status": "complete",
                "meals": [
                    {"time": "07:30:00", "carbohydrate_g": 50, "source": "manual"},
                    {"time": "12:30:00", "carbohydrate_g": 70, "source": "cv_confirmed"},
                    {"time": "19:30:00", "carbohydrate_g": 65, "source": "manual"},
                ],
                "drinks": [
                    {"time": "12:45:00", "volume_ml": 300, "sugar_g": 10, "source": "manual"}
                ],
            }
        )
    return {
        "profile": {
            "age_years": 44,
            "height_cm": 165,
            "weight_kg": 70,
            "family_history_diabetes": False,
            "hypertension": False,
        },
        "observation_window_days": 14,
        "days": days,
    }


@pytest.fixture
def complete_request() -> RiskRequest:
    return RiskRequest.model_validate(request_payload())

