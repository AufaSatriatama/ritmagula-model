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


class FoodQuality(StrictModel):
    passed: bool
    width_px: int | None = None
    height_px: int | None = None
    format: str | None = None
    blur_score: float | None = None
    mean_luminance: float | None = None
    flags: list[str] = Field(default_factory=list)


class BoundingBox(StrictModel):
    x_min: int = Field(ge=0)
    y_min: int = Field(ge=0)
    x_max: int = Field(ge=0)
    y_max: int = Field(ge=0)


class MaskRLE(StrictModel):
    size: tuple[int, int]
    counts: list[int]


class FoodCandidate(StrictModel):
    label: str
    probability: float = Field(ge=0, le=1)


class PortionPreset(str, Enum):
    small = "small"
    medium = "medium"
    large = "large"
    custom = "custom"


class PortionSuggestion(StrictModel):
    preset: Literal["small", "medium", "large"]
    mass_g: float = Field(gt=0, le=2000)
    label: str


class FoodConfirmationQuestion(StrictModel):
    id: Literal[
        "portion_mass_g",
        "added_oil_teaspoons",
        "coconut_milk_tablespoons",
        "added_sugar_teaspoons",
        "sweetened_condensed_milk_tablespoons",
    ]
    prompt: str
    unit: str
    minimum: float = Field(ge=0)
    maximum: float = Field(gt=0)
    default: float = Field(ge=0)


class NumericInterval(StrictModel):
    estimate: float = Field(ge=0)
    lower_90: float = Field(ge=0)
    upper_90: float = Field(ge=0)
    unit: str

    @model_validator(mode="after")
    def validate_interval(self) -> "NumericInterval":
        if not self.lower_90 <= self.estimate <= self.upper_90:
            raise ValueError("nutrition estimate must lie inside its interval")
        return self


class NutritionPrediction(StrictModel):
    mass: NumericInterval
    calories: NumericInterval
    carbohydrate: NumericInterval
    protein: NumericInterval
    fat: NumericInterval
    atwater_calories: float = Field(ge=0)
    atwater_relative_error: float = Field(ge=0)
    atwater_consistent: bool


class FoodAnalyzeResponse(StrictModel):
    request_id: str
    status: Literal["ok", "partial", "abstained"]
    clinical_use_allowed: Literal[False] = False
    quality: FoodQuality
    mask: MaskRLE | None = None
    bounding_box: BoundingBox | None = None
    candidates: list[FoodCandidate] = Field(default_factory=list, max_length=3)
    unknown_food: bool | None = None
    nutrition: NutritionPrediction | None = None
    requires_user_confirmation: Literal[True] = True
    model_versions: dict[str, str] = Field(default_factory=dict)
    abstention_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    usage_mode: Literal["strict_research", "mvp_assist"] = "strict_research"
    evidence_grade: Literal["research_promoted", "experimental_assist"] = "research_promoted"
    portion_suggestions: list[PortionSuggestion] = Field(default_factory=list, max_length=3)
    confirmation_questions: list[FoodConfirmationQuestion] = Field(default_factory=list, max_length=5)
    nutrition_profile_version: str | None = None


class FoodModifierInput(StrictModel):
    added_oil_teaspoons: float = Field(default=0, ge=0, le=12)
    coconut_milk_tablespoons: float = Field(default=0, ge=0, le=20)
    added_sugar_teaspoons: float = Field(default=0, ge=0, le=25)
    sweetened_condensed_milk_tablespoons: float = Field(default=0, ge=0, le=12)


class FoodConfirmationRequest(StrictModel):
    analysis_request_id: str = Field(min_length=8, max_length=64)
    selected_label: str = Field(min_length=2, max_length=100)
    portion_preset: PortionPreset = PortionPreset.medium
    portion_mass_g: float | None = Field(default=None, ge=10, le=2000)
    servings: float = Field(default=1, gt=0, le=10)
    eaten_fraction: float = Field(default=1, gt=0, le=1)
    modifiers: FoodModifierInput = Field(default_factory=FoodModifierInput)
    meal_time: time
    confirmed_by_user: Literal[True]

    @model_validator(mode="after")
    def require_custom_mass(self) -> "FoodConfirmationRequest":
        if self.portion_preset == PortionPreset.custom and self.portion_mass_g is None:
            raise ValueError("portion_mass_g is required when portion_preset=custom")
        return self


class SexAtBirth(str, Enum):
    female = "female"
    male = "male"


class InputProvenance(StrictModel):
    source: Literal["manual", "barcode", "ocr", "food_cv", "wearable"]
    confirmed_by_user: bool
    source_version: str | None = Field(default=None, max_length=100)


class ConfirmedMealTotal(StrictModel):
    time: time
    calories_kcal: float = Field(ge=0, le=5000)
    carbohydrate_g: float = Field(ge=0, le=800)
    protein_g: float = Field(ge=0, le=500)
    fat_g: float = Field(ge=0, le=500)
    sugar_g: float | None = Field(default=None, ge=0, le=500)
    fiber_g: float | None = Field(default=None, ge=0, le=200)
    provenance: InputProvenance

    @model_validator(mode="after")
    def require_confirmation(self) -> "ConfirmedMealTotal":
        if not self.provenance.confirmed_by_user:
            raise ValueError("meal totals must be confirmed by the user before risk inference")
        return self


class FoodNutritionBasis(StrictModel):
    catalog_version: str
    source_name: str
    source_url: str
    source_year: int
    basis_food: str
    exact_food_match: bool
    portion_method: Literal["preset", "user_measured"]
    recipe_relative_uncertainty: float = Field(ge=0, le=1)
    notes: list[str] = Field(default_factory=list)


class FoodConfirmResponse(StrictModel):
    request_id: str
    analysis_request_id: str
    status: Literal["confirmed"] = "confirmed"
    clinical_use_allowed: Literal[False] = False
    selected_label: str
    display_name: str
    portion_mass: NumericInterval
    nutrition: NutritionPrediction
    basis: FoodNutritionBasis
    journal_meal: ConfirmedMealTotal
    model_versions: dict[str, str]
    warnings: list[str]


class RiskDayV2(StrictModel):
    date: date
    hourly_mims: list[float | None] = Field(min_length=24, max_length=24)
    wear_hours: float = Field(ge=0, le=24)
    steps: int | None = Field(default=None, ge=0, le=100_000)
    meals: list[ConfirmedMealTotal] = Field(default_factory=list, max_length=20)


class RiskProfileV2(StrictModel):
    age_years: int = Field(ge=20, le=60)
    sex_at_birth: SexAtBirth
    height_cm: float = Field(ge=120, le=230)
    weight_kg: float = Field(ge=30, le=300)
    waist_circumference_cm: float | None = Field(default=None, ge=50, le=200)
    family_history_diabetes: bool | None = None
    hypertension: bool | None = None
    pregnant: bool = False
    diagnosed_diabetes: bool = False
    taking_diabetes_medication: bool = False

    @model_validator(mode="after")
    def validate_intended_population(self) -> "RiskProfileV2":
        if self.pregnant:
            raise ValueError("the model is not intended for pregnancy")
        if self.diagnosed_diabetes or self.taking_diabetes_medication:
            raise ValueError("the model is not intended for diagnosed or treated diabetes")
        return self


class RiskRequestV2(StrictModel):
    profile: RiskProfileV2
    observation_window_days: Literal[14] = 14
    days: list[RiskDayV2] = Field(min_length=1, max_length=14)
    client_reference: str | None = Field(default=None, max_length=100)

    @model_validator(mode="after")
    def validate_days(self) -> "RiskRequestV2":
        dates = [day.date for day in self.days]
        if len(dates) != len(set(dates)):
            raise ValueError("days must have unique dates")
        if dates and (max(dates) - min(dates)).days > 13:
            raise ValueError("v2 observations must fit within one 14-day interval")
        return self


class ModalityQuality(StrictModel):
    window: Literal["days_1_7", "days_8_14"]
    valid_activity_days: int = Field(ge=0, le=7)
    confirmed_meal_days: int = Field(ge=0, le=7)
    completeness: float = Field(ge=0, le=1)
    usable: bool


class RiskFactorV2(StrictModel):
    feature: str
    direction: Literal["increases", "decreases"]
    importance: float = Field(ge=0)
    description: str


class RiskResponseV2(StrictModel):
    request_id: str
    status: Literal["ok", "abstained"]
    clinical_use_allowed: Literal[False] = False
    class_probabilities: dict[Literal["normal", "prediabetes", "diabetes_range"], float] | None = None
    dysglycemia_probability: float | None = Field(default=None, ge=0, le=1)
    conformal_prediction_set: list[Literal["normal", "prediabetes", "diabetes_range"]] = Field(default_factory=list)
    risk_level: Literal["lebih_rendah", "meningkat", "tinggi", "tidak_pasti"] | None = None
    modality_quality: list[ModalityQuality]
    abstention_reasons: list[str] = Field(default_factory=list)
    driving_factors: list[RiskFactorV2] = Field(default_factory=list)
    uncertainty: dict[str, float | str | bool] = Field(default_factory=dict)
    model_versions: dict[str, str]
    recommendation: str
    warnings: list[str]
