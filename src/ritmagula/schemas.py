from __future__ import annotations

from datetime import date, time
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EvidenceSource(str, Enum):
    manual = "manual"
    barcode = "barcode"
    ocr_confirmed = "ocr_confirmed"
    cv_confirmed = "cv_confirmed"


class IntakeLogStatus(str, Enum):
    complete = "complete"
    partial = "partial"
    missing = "missing"


class MealEvent(StrictModel):
    time: time
    carbohydrate_g: float | None = Field(default=None, ge=0, le=500)
    source: EvidenceSource = EvidenceSource.manual


class DrinkEvent(StrictModel):
    time: time
    volume_ml: float = Field(ge=0, le=5000)
    sugar_g: float | None = Field(default=None, ge=0, le=300)
    source: EvidenceSource = EvidenceSource.manual


class DailyObservation(StrictModel):
    date: date
    wear_hours: float | None = Field(default=None, ge=0, le=24)
    steps: int | None = Field(default=None, ge=0, le=100_000)
    moderate_activity_minutes: float | None = Field(default=None, ge=0, le=1_440)
    sedentary_minutes: float | None = Field(default=None, ge=0, le=1_440)
    post_meal_activity_minutes: float | None = Field(default=None, ge=0, le=360)
    intake_log_status: IntakeLogStatus = IntakeLogStatus.missing
    meals: list[MealEvent] = Field(default_factory=list, max_length=20)
    drinks: list[DrinkEvent] = Field(default_factory=list, max_length=30)


class UserProfile(StrictModel):
    age_years: int = Field(ge=18, le=79)
    height_cm: float | None = Field(default=None, ge=120, le=230)
    weight_kg: float | None = Field(default=None, ge=30, le=300)
    family_history_diabetes: bool | None = None
    hypertension: bool | None = None


class RiskRequest(StrictModel):
    profile: UserProfile
    observation_window_days: Literal[14] = 14
    days: list[DailyObservation] = Field(min_length=1, max_length=31)
    client_reference: str | None = Field(default=None, max_length=100)

    @model_validator(mode="after")
    def validate_day_set(self) -> "RiskRequest":
        dates = [item.date for item in self.days]
        if len(dates) != len(set(dates)):
            raise ValueError("days must contain at most one observation per date")
        if dates and (max(dates) - min(dates)).days > 30:
            raise ValueError("days must fall within a 31-day collection interval")
        return self


class QualityCheck(StrictModel):
    passed: bool
    grade: Literal["A", "B", "C"]
    days_received: int
    observation_span_days: int
    activity_valid_days: int
    intake_complete_days: int
    joint_valid_days: int
    activity_coverage: float
    intake_coverage: float
    overall_completeness: float
    issues: list[str]
    required_actions: list[str]


class Factor(StrictModel):
    feature: str
    label: str
    value: float | None
    contribution_log_odds: float


class RiskResponse(StrictModel):
    request_id: str
    status: Literal["ok", "insufficient_data"]
    model_version: str
    model_mode: str
    clinical_use_allowed: bool
    quality: QualityCheck
    risk_probability: float | None = None
    risk_level: Literal["lebih_rendah", "meningkat", "tinggi"] | None = None
    threshold_used: float | None = None
    main_risk_factors: list[Factor] = Field(default_factory=list)
    protective_factors: list[Factor] = Field(default_factory=list)
    recommendation: str
    warnings: list[str]

