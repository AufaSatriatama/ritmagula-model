"""Create non-personal v2 contract examples (examples are not training data)."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(days: int) -> dict[str, object]:
    start = date(2026, 7, 1)
    records: list[dict[str, object]] = []
    for index in range(days):
        records.append(
            {
                "date": (start + timedelta(days=index)).isoformat(),
                "wear_hours": 13.5,
                "steps": 6200 + (index % 4) * 250,
                "hourly_mims": [float(8 + ((hour + index) % 10)) for hour in range(24)],
                "meals": [
                    {
                        "time": "12:45:00",
                        "calories_kcal": 680,
                        "carbohydrate_g": 88,
                        "protein_g": 28,
                        "fat_g": 23,
                        "sugar_g": 11,
                        "fiber_g": 7,
                        "provenance": {
                            "source": "food_cv",
                            "confirmed_by_user": True,
                            "source_version": "food-model-version-from-response",
                        },
                    }
                ],
            }
        )
    return {
        "profile": {
            "age_years": 46,
            "sex_at_birth": "female",
            "height_cm": 165,
            "weight_kg": 74,
            "family_history_diabetes": True,
            "hypertension": False,
        },
        "observation_window_days": 14,
        "days": records,
    }


if __name__ == "__main__":
    output = ROOT / "examples"
    output.mkdir(parents=True, exist_ok=True)
    for name, days in [("risk_v2_complete.json", 14), ("risk_v2_incomplete.json", 3)]:
        (output / name).write_text(
            json.dumps(build(days), indent=2) + "\n", encoding="utf-8"
        )
