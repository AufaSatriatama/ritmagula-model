from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(days: int) -> dict:
    start = date(2026, 7, 1)
    records = []
    for index in range(days):
        current = start + timedelta(days=index)
        records.append(
            {
                "date": current.isoformat(),
                "wear_hours": 13.2,
                "steps": 4800 + (index % 4) * 350,
                "moderate_activity_minutes": 18 + (index % 3) * 2,
                "sedentary_minutes": 610 - (index % 3) * 10,
                "post_meal_activity_minutes": 6 + (index % 2) * 2,
                "intake_log_status": "complete",
                "meals": [
                    {"time": "07:30:00", "carbohydrate_g": 55, "source": "manual"},
                    {"time": "12:45:00", "carbohydrate_g": 82, "source": "cv_confirmed"},
                    {"time": "20:35:00", "carbohydrate_g": 74, "source": "manual"},
                ],
                "drinks": [
                    {
                        "time": "13:00:00",
                        "volume_ml": 350,
                        "sugar_g": 24 if index % 2 == 0 else 0,
                        "source": "manual",
                    }
                ],
            }
        )
    return {
        "profile": {
            "age_years": 46,
            "height_cm": 165,
            "weight_kg": 78,
            "family_history_diabetes": True,
            "hypertension": False,
        },
        "observation_window_days": 14,
        "days": records,
        "client_reference": "mobile-example-001",
    }


def main() -> None:
    output = ROOT / "examples"
    output.mkdir(parents=True, exist_ok=True)
    (output / "complete_request.json").write_text(
        json.dumps(build(14), indent=2), encoding="utf-8"
    )
    (output / "insufficient_request.json").write_text(
        json.dumps(build(5), indent=2), encoding="utf-8"
    )
    print(f"wrote example payloads to {output}")


if __name__ == "__main__":
    main()

