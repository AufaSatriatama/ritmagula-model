from __future__ import annotations

import math
from collections import defaultdict
from datetime import time
from statistics import fmean, pstdev

from .schemas import IntakeLogStatus, QualityCheck, RiskRequest


FEATURE_NAMES = [
    "age_years",
    "bmi",
    "family_history_diabetes",
    "hypertension",
    "mean_steps",
    "step_variability",
    "mean_moderate_activity_minutes",
    "mean_sedentary_minutes",
    "mean_post_meal_activity_minutes",
    "late_meal_ratio",
    "meal_time_variability_minutes",
    "mean_carbohydrate_g",
    "sugary_drink_days_per_week",
    "mean_beverage_sugar_g",
    "data_completeness",
]


FEATURE_LABELS = {
    "age_years": "usia",
    "bmi": "indeks massa tubuh",
    "family_history_diabetes": "riwayat keluarga diabetes",
    "hypertension": "riwayat hipertensi",
    "mean_steps": "rata-rata langkah harian",
    "step_variability": "ketidakstabilan langkah antarhari",
    "mean_moderate_activity_minutes": "aktivitas intensitas sedang",
    "mean_sedentary_minutes": "durasi sedentari",
    "mean_post_meal_activity_minutes": "aktivitas setelah makan",
    "late_meal_ratio": "proporsi makan setelah pukul 20.00",
    "meal_time_variability_minutes": "ketidakteraturan waktu makan",
    "mean_carbohydrate_g": "rata-rata karbohidrat tercatat",
    "sugary_drink_days_per_week": "hari dengan minuman berpemanis per minggu",
    "mean_beverage_sugar_g": "rata-rata gula dari minuman",
    "data_completeness": "kelengkapan data",
}


def _mean(values: list[float]) -> float | None:
    return fmean(values) if values else None


def _time_minutes(value: time) -> int:
    return value.hour * 60 + value.minute


def _activity_valid(day) -> bool:
    return day.wear_hours is not None and day.wear_hours >= 10 and day.steps is not None


def _meal_time_variability(request: RiskRequest) -> float | None:
    """Average variability of meal slots across days.

    Comparing breakfast with dinner would inflate variability. Meals are therefore
    sorted within each complete day and compared by ordinal slot (first, second,
    third), retaining slots observed on at least three days.
    """

    by_slot: dict[int, list[float]] = defaultdict(list)
    for day in request.days:
        if day.intake_log_status != IntakeLogStatus.complete:
            continue
        times = sorted(_time_minutes(meal.time) for meal in day.meals)
        for slot, minute in enumerate(times[:4]):
            by_slot[slot].append(float(minute))
    deviations = [pstdev(values) for values in by_slot.values() if len(values) >= 3]
    return fmean(deviations) if deviations else None


def assess_quality(request: RiskRequest) -> QualityCheck:
    days = sorted(request.days, key=lambda item: item.date)
    days_received = len(days)
    span = (days[-1].date - days[0].date).days + 1 if days else 0
    activity_valid_days = sum(_activity_valid(day) for day in days)
    intake_complete_days = sum(
        day.intake_log_status == IntakeLogStatus.complete and len(day.meals) >= 2
        for day in days
    )
    joint_valid_days = sum(
        _activity_valid(day)
        and day.intake_log_status == IntakeLogStatus.complete
        and len(day.meals) >= 2
        for day in days
    )
    denominator = request.observation_window_days
    activity_coverage = min(activity_valid_days / denominator, 1.0)
    intake_coverage = min(intake_complete_days / denominator, 1.0)
    profile_fields = [
        request.profile.height_cm,
        request.profile.weight_kg,
        request.profile.family_history_diabetes,
        request.profile.hypertension,
    ]
    profile_completeness = sum(value is not None for value in profile_fields) / len(profile_fields)
    overall = 0.45 * activity_coverage + 0.40 * intake_coverage + 0.15 * profile_completeness

    issues: list[str] = []
    actions: list[str] = []
    if span < 12:
        issues.append("rentang observasi belum mencakup sekurangnya 12 hari")
        actions.append(f"lanjutkan pengumpulan setidaknya {12 - span} hari kalender")
    if activity_valid_days < 10:
        issues.append("kurang dari 10 hari memiliki data aktivitas dengan wear time >=10 jam")
        actions.append(f"lengkapi {10 - activity_valid_days} hari aktivitas valid")
    if intake_complete_days < 8:
        issues.append("kurang dari 8 hari memiliki jurnal asupan lengkap dan >=2 waktu makan")
        actions.append(f"lengkapi {8 - intake_complete_days} hari jurnal makan/minum")
    if joint_valid_days < 8:
        issues.append("kurang dari 8 hari memiliki aktivitas dan jurnal asupan pada hari yang sama")
        actions.append(f"lengkapi {8 - joint_valid_days} hari data multimodal yang selaras")
    if profile_completeness < 0.75:
        issues.append("profil dasar belum cukup lengkap")
        actions.append("lengkapi tinggi, berat, riwayat keluarga, dan hipertensi")

    passed = not issues
    if passed and activity_valid_days >= 12 and intake_complete_days >= 10 and overall >= 0.88:
        grade = "A"
    elif passed:
        grade = "B"
    else:
        grade = "C"

    return QualityCheck(
        passed=passed,
        grade=grade,
        days_received=days_received,
        observation_span_days=span,
        activity_valid_days=activity_valid_days,
        intake_complete_days=intake_complete_days,
        joint_valid_days=joint_valid_days,
        activity_coverage=round(activity_coverage, 4),
        intake_coverage=round(intake_coverage, 4),
        overall_completeness=round(overall, 4),
        issues=issues,
        required_actions=actions,
    )


def extract_features(request: RiskRequest, quality: QualityCheck | None = None) -> dict[str, float | None]:
    quality = quality or assess_quality(request)
    profile = request.profile
    bmi = None
    if profile.height_cm is not None and profile.weight_kg is not None:
        bmi = profile.weight_kg / ((profile.height_cm / 100.0) ** 2)

    activity_days = [day for day in request.days if _activity_valid(day)]
    steps = [float(day.steps) for day in activity_days if day.steps is not None]
    moderate = [
        float(day.moderate_activity_minutes)
        for day in activity_days
        if day.moderate_activity_minutes is not None
    ]
    sedentary = [
        float(day.sedentary_minutes)
        for day in activity_days
        if day.sedentary_minutes is not None
    ]
    post_meal = [
        float(day.post_meal_activity_minutes)
        for day in activity_days
        if day.post_meal_activity_minutes is not None
    ]

    intake_days = [
        day
        for day in request.days
        if day.intake_log_status == IntakeLogStatus.complete and len(day.meals) >= 2
    ]
    meal_times = [meal.time for day in intake_days for meal in day.meals]
    late_meals = sum(_time_minutes(value) >= 20 * 60 for value in meal_times)
    carbs_by_day = [
        sum(meal.carbohydrate_g for meal in day.meals if meal.carbohydrate_g is not None)
        for day in intake_days
        if any(meal.carbohydrate_g is not None for meal in day.meals)
    ]
    sugary_days = sum(
        any((drink.sugar_g or 0) >= 5 for drink in day.drinks) for day in intake_days
    )
    beverage_sugar_by_day = [
        sum(drink.sugar_g or 0 for drink in day.drinks) for day in intake_days
    ]
    step_mean = _mean(steps)
    step_variability = None
    if len(steps) >= 2 and step_mean and step_mean > 0:
        step_variability = pstdev(steps) / step_mean

    features: dict[str, float | None] = {
        "age_years": float(profile.age_years),
        "bmi": bmi,
        "family_history_diabetes": None
        if profile.family_history_diabetes is None
        else float(profile.family_history_diabetes),
        "hypertension": None if profile.hypertension is None else float(profile.hypertension),
        "mean_steps": step_mean,
        "step_variability": step_variability,
        "mean_moderate_activity_minutes": _mean(moderate),
        "mean_sedentary_minutes": _mean(sedentary),
        "mean_post_meal_activity_minutes": _mean(post_meal),
        "late_meal_ratio": late_meals / len(meal_times) if meal_times else None,
        "meal_time_variability_minutes": _meal_time_variability(request),
        "mean_carbohydrate_g": _mean(carbs_by_day),
        "sugary_drink_days_per_week": (
            sugary_days * 7.0 / len(intake_days) if intake_days else None
        ),
        "mean_beverage_sugar_g": _mean(beverage_sugar_by_day),
        "data_completeness": quality.overall_completeness,
    }
    if list(features) != FEATURE_NAMES:
        raise RuntimeError("feature contract drift detected")
    for name, value in features.items():
        if value is not None and not math.isfinite(value):
            features[name] = None
    return features

