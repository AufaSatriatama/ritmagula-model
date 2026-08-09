"""Seven-day window construction shared by training and inference."""

from __future__ import annotations

from collections.abc import Sequence
from statistics import fmean, pstdev

import numpy as np

from .schemas import ModalityQuality, RiskDayV2, RiskProfileV2


RISK_FEATURE_NAMES = [
    "age_years",
    "sex_male",
    "bmi",
    "waist_circumference_cm",
    "waist_to_height_ratio",
    "family_history_diabetes",
    "hypertension",
    *[f"activity_hour_{hour:02d}" for hour in range(24)],
    "activity_mean",
    "activity_cv",
    "steps_mean",
    "calories_mean",
    "carbohydrate_mean",
    "protein_mean",
    "fat_mean",
    "sugar_mean",
    "fiber_mean",
    "late_meal_ratio",
    "valid_activity_days",
    "confirmed_meal_days",
    "activity_missing_fraction",
    "nutrition_missing",
    "family_history_missing",
    "hypertension_missing",
    "waist_circumference_missing",
]


def _mean_or_nan(values: Sequence[float]) -> float:
    return float(fmean(values)) if values else float("nan")


def assess_window(days: Sequence[RiskDayV2], name: str) -> ModalityQuality:
    activity_days = sum(
        day.wear_hours >= 10 and sum(value is not None for value in day.hourly_mims) >= 18
        for day in days
    )
    meal_days = sum(bool(day.meals) for day in days)
    activity_fraction = min(activity_days / 7, 1.0)
    meal_fraction = min(meal_days / 7, 1.0)
    completeness = 0.65 * activity_fraction + 0.35 * meal_fraction
    return ModalityQuality(
        window=name,
        valid_activity_days=activity_days,
        confirmed_meal_days=meal_days,
        completeness=round(completeness, 6),
        usable=activity_days >= 4 and meal_days >= 3,
    )


def split_windows(days: Sequence[RiskDayV2]) -> list[tuple[str, list[RiskDayV2]]]:
    if not days:
        return [("days_1_7", []), ("days_8_14", [])]
    ordered = sorted(days, key=lambda day: day.date)
    start = ordered[0].date
    first = [day for day in ordered if (day.date - start).days <= 6]
    second = [day for day in ordered if 7 <= (day.date - start).days <= 13]
    return [("days_1_7", first), ("days_8_14", second)]


def extract_window_features(profile: RiskProfileV2, days: Sequence[RiskDayV2]) -> dict[str, float]:
    valid_activity = [
        day
        for day in days
        if day.wear_hours >= 10 and sum(value is not None for value in day.hourly_mims) >= 18
    ]
    hourly: list[float] = []
    missing_hour_count = 0
    for hour in range(24):
        values = [float(day.hourly_mims[hour]) for day in valid_activity if day.hourly_mims[hour] is not None]
        hourly.append(_mean_or_nan(values))
        missing_hour_count += len(valid_activity) - len(values)
    flat_activity = [
        float(value)
        for day in valid_activity
        for value in day.hourly_mims
        if value is not None
    ]
    activity_mean = _mean_or_nan(flat_activity)
    activity_cv = (
        pstdev(flat_activity) / activity_mean
        if len(flat_activity) > 1 and activity_mean > 0
        else float("nan")
    )
    steps = [float(day.steps) for day in valid_activity if day.steps is not None]
    meal_days = [day for day in days if day.meals]

    def per_day(field: str) -> list[float]:
        return [sum(float(getattr(meal, field) or 0) for meal in day.meals) for day in meal_days]

    all_meals = [meal for day in meal_days for meal in day.meals]
    late_ratio = (
        sum(meal.time.hour >= 20 for meal in all_meals) / len(all_meals)
        if all_meals
        else float("nan")
    )
    bmi = profile.weight_kg / ((profile.height_cm / 100) ** 2)
    features = {
        "age_years": float(profile.age_years),
        "sex_male": float(profile.sex_at_birth.value == "male"),
        "bmi": float(bmi),
        "waist_circumference_cm": (
            float(profile.waist_circumference_cm)
            if profile.waist_circumference_cm is not None
            else float("nan")
        ),
        "waist_to_height_ratio": (
            float(profile.waist_circumference_cm / profile.height_cm)
            if profile.waist_circumference_cm is not None
            else float("nan")
        ),
        "family_history_diabetes": float(profile.family_history_diabetes)
        if profile.family_history_diabetes is not None
        else float("nan"),
        "hypertension": float(profile.hypertension) if profile.hypertension is not None else float("nan"),
        **{f"activity_hour_{hour:02d}": hourly[hour] for hour in range(24)},
        "activity_mean": activity_mean,
        "activity_cv": activity_cv,
        "steps_mean": _mean_or_nan(steps),
        "calories_mean": _mean_or_nan(per_day("calories_kcal")),
        "carbohydrate_mean": _mean_or_nan(per_day("carbohydrate_g")),
        "protein_mean": _mean_or_nan(per_day("protein_g")),
        "fat_mean": _mean_or_nan(per_day("fat_g")),
        "sugar_mean": _mean_or_nan(per_day("sugar_g")),
        "fiber_mean": _mean_or_nan(per_day("fiber_g")),
        "late_meal_ratio": late_ratio,
        "valid_activity_days": float(len(valid_activity)),
        "confirmed_meal_days": float(len(meal_days)),
        "activity_missing_fraction": float(missing_hour_count / max(len(valid_activity) * 24, 1)),
        "nutrition_missing": float(not meal_days),
        "family_history_missing": float(profile.family_history_diabetes is None),
        "hypertension_missing": float(profile.hypertension is None),
        "waist_circumference_missing": float(profile.waist_circumference_cm is None),
    }
    if list(features) != RISK_FEATURE_NAMES:
        raise RuntimeError("risk feature contract drift")
    return features


def feature_vector(features: dict[str, float]) -> np.ndarray:
    return np.asarray([[features[name] for name in RISK_FEATURE_NAMES]], dtype=np.float32)
