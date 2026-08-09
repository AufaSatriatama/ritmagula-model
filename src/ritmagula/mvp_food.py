"""User-confirmed, source-backed nutrition estimation for the assistive food MVP."""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

from .schemas import (
    ConfirmedMealTotal,
    FoodConfirmResponse,
    FoodConfirmationQuestion,
    FoodConfirmationRequest,
    FoodNutritionBasis,
    InputProvenance,
    NumericInterval,
    NutritionPrediction,
    PortionPreset,
    PortionSuggestion,
)


class FoodProfileError(ValueError):
    """Raised when the catalog or a user-selected profile is invalid."""


QUESTION_METADATA: dict[str, tuple[str, str, float, float]] = {
    "portion_mass_g": (
        "Jika tersedia, timbang bagian yang dimakan. Kosongkan untuk memakai ukuran porsi.",
        "g",
        10,
        2000,
    ),
    "added_oil_teaspoons": (
        "Perkiraan minyak tambahan pada porsi ini?",
        "sdt",
        0,
        12,
    ),
    "coconut_milk_tablespoons": (
        "Perkiraan santan pada porsi ini?",
        "sdm",
        0,
        20,
    ),
    "added_sugar_teaspoons": (
        "Perkiraan gula tambahan pada porsi ini?",
        "sdt",
        0,
        25,
    ),
    "sweetened_condensed_milk_tablespoons": (
        "Perkiraan susu kental manis pada porsi ini?",
        "sdm",
        0,
        12,
    ),
}


def _rounded_interval(estimate: float, lower: float, upper: float, unit: str) -> NumericInterval:
    estimate = max(float(estimate), 0.0)
    lower = min(max(float(lower), 0.0), estimate)
    upper = max(float(upper), estimate)
    return NumericInterval(
        estimate=round(estimate, 2),
        lower_90=round(lower, 2),
        upper_90=round(upper, 2),
        unit=unit,
    )


class FoodMvpEstimator:
    """Estimate a wide nutrition range only after explicit user confirmation."""

    def __init__(self, catalog_path: str | Path | None = None):
        path = Path(catalog_path or Path(__file__).with_name("data") / "mvp_food_profiles.json")
        try:
            raw = path.read_bytes()
            self.catalog: dict[str, Any] = json.loads(raw.decode("utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise FoodProfileError(f"cannot read MVP food profile catalog: {path}") from exc
        self.catalog_path = path
        self.catalog_sha256 = hashlib.sha256(raw).hexdigest()
        self._validate()

    def _validate(self) -> None:
        if self.catalog.get("schema_version") != 1:
            raise FoodProfileError("unsupported MVP food profile schema")
        if self.catalog.get("synthetic") is not False:
            raise FoodProfileError("MVP food profiles must be natural-data references")
        if self.catalog.get("clinical_use_allowed") is not False:
            raise FoodProfileError("clinical use must remain disabled")
        source = self.catalog.get("source", {})
        if not source.get("url") or len(str(source.get("pdf_sha256", ""))) != 64:
            raise FoodProfileError("MVP food profile source provenance is incomplete")
        templates = self.catalog.get("templates", {})
        foods = self.catalog.get("foods", {})
        if not templates or not foods:
            raise FoodProfileError("MVP food profile catalog is empty")
        for label, food in foods.items():
            if food.get("template") not in templates:
                raise FoodProfileError(f"food {label} references an unknown template")
            if not 0 <= float(food.get("relative_uncertainty", -1)) <= 1:
                raise FoodProfileError(f"food {label} has invalid uncertainty")
            low = float(food.get("minimum_serving_g", 0))
            point = float(food.get("default_serving_g", 0))
            high = float(food.get("maximum_serving_g", 0))
            if not 0 < low <= point <= high <= 2000:
                raise FoodProfileError(f"food {label} has invalid serving bounds")
            for modifier in food.get("suggested_modifiers", []):
                if modifier not in self.catalog.get("modifier_nutrition", {}):
                    raise FoodProfileError(f"food {label} references an unknown modifier")

    @property
    def version(self) -> str:
        return str(self.catalog["catalog_version"])

    def normalize_label(self, label: str) -> str:
        normalized = label.strip().lower().replace("_", "-").replace(" ", "-")
        while "--" in normalized:
            normalized = normalized.replace("--", "-")
        if normalized not in self.catalog["foods"]:
            raise FoodProfileError("selected_label is not available in the MVP catalog")
        return normalized

    def _food(self, label: str) -> tuple[str, dict[str, Any], dict[str, Any]]:
        normalized = self.normalize_label(label)
        food = self.catalog["foods"][normalized]
        template = self.catalog["templates"][food["template"]]
        return normalized, food, template

    def portion_suggestions(self, label: str) -> list[PortionSuggestion]:
        _, food, _ = self._food(label)
        default = float(food["default_serving_g"])
        return [
            PortionSuggestion(preset="small", mass_g=round(default * 0.7, 1), label="Kecil"),
            PortionSuggestion(preset="medium", mass_g=round(default, 1), label="Sedang"),
            PortionSuggestion(preset="large", mass_g=round(default * 1.45, 1), label="Besar"),
        ]

    def confirmation_questions(self, label: str) -> list[FoodConfirmationQuestion]:
        _, food, _ = self._food(label)
        identifiers = ["portion_mass_g", *food.get("suggested_modifiers", [])]
        result: list[FoodConfirmationQuestion] = []
        for identifier in identifiers:
            prompt, unit, minimum, maximum = QUESTION_METADATA[identifier]
            result.append(
                FoodConfirmationQuestion(
                    id=identifier,
                    prompt=prompt,
                    unit=unit,
                    minimum=minimum,
                    maximum=maximum,
                    default=0,
                )
            )
        return result

    def public_catalog(self) -> dict[str, Any]:
        foods = [
            {
                "label": label,
                "display_name": food["display_name"],
                "default_serving_g": food["default_serving_g"],
                "exact_food_match": bool(food["exact_food_match"]),
            }
            for label, food in sorted(self.catalog["foods"].items())
        ]
        return {
            "catalog_version": self.version,
            "catalog_sha256": self.catalog_sha256,
            "source": self.catalog["source"],
            "foods": foods,
            "clinical_use_allowed": False,
        }

    @staticmethod
    def _portion_bounds(
        food: dict[str, Any], request: FoodConfirmationRequest
    ) -> tuple[float, float, float, str]:
        servings_consumed = request.servings * request.eaten_fraction
        if request.portion_mass_g is not None:
            point = request.portion_mass_g * servings_consumed
            return point, point * 0.95, point * 1.05, "user_measured"
        default = float(food["default_serving_g"])
        minimum = float(food["minimum_serving_g"])
        maximum = float(food["maximum_serving_g"])
        if request.portion_preset == PortionPreset.small:
            point, low, high = default * 0.7, minimum * 0.8, default * 0.9
        elif request.portion_preset == PortionPreset.large:
            point, low, high = default * 1.45, default * 1.15, maximum * 1.25
        else:
            point, low, high = default, minimum, maximum
        return (
            point * servings_consumed,
            min(low, point) * servings_consumed,
            max(high, point) * servings_consumed,
            "preset",
        )

    def estimate(
        self,
        request: FoodConfirmationRequest,
        *,
        model_versions: dict[str, str],
    ) -> FoodConfirmResponse:
        label, food, template = self._food(request.selected_label)
        mass, mass_low, mass_high, portion_method = self._portion_bounds(food, request)
        if mass > 2000:
            raise FoodProfileError("confirmed consumed mass must not exceed 2000 g")
        uncertainty = float(food["relative_uncertainty"])
        consumed_multiplier = request.servings * request.eaten_fraction
        modifiers = request.modifiers.model_dump()
        names = ["calories", "carbohydrate", "protein", "fat"]
        estimates: dict[str, float] = {}
        lower: dict[str, float] = {}
        upper: dict[str, float] = {}
        for name in names:
            density = float(template[name]) / 100.0
            modifier_value = sum(
                float(amount)
                * float(self.catalog["modifier_nutrition"][modifier][name])
                * consumed_multiplier
                for modifier, amount in modifiers.items()
            )
            base_point = density * mass
            base_low = density * mass_low * (1.0 - uncertainty)
            base_high = density * mass_high * (1.0 + uncertainty)
            estimates[name] = base_point + modifier_value
            lower[name] = base_low + modifier_value * 0.85
            upper[name] = base_high + modifier_value * 1.15

        limits = {"calories": 5000, "carbohydrate": 800, "protein": 500, "fat": 500}
        for name, limit in limits.items():
            if estimates[name] > limit:
                raise FoodProfileError(f"confirmed {name} exceeds the journal safety limit")

        nutrition = NutritionPrediction(
            mass=_rounded_interval(mass, mass_low, mass_high, "g"),
            calories=_rounded_interval(estimates["calories"], lower["calories"], upper["calories"], "kcal"),
            carbohydrate=_rounded_interval(estimates["carbohydrate"], lower["carbohydrate"], upper["carbohydrate"], "g"),
            protein=_rounded_interval(estimates["protein"], lower["protein"], upper["protein"], "g"),
            fat=_rounded_interval(estimates["fat"], lower["fat"], upper["fat"], "g"),
            atwater_calories=round(
                4 * estimates["carbohydrate"] + 4 * estimates["protein"] + 9 * estimates["fat"],
                2,
            ),
            atwater_relative_error=0,
            atwater_consistent=True,
        )
        relative_error = abs(nutrition.calories.estimate - nutrition.atwater_calories) / max(
            nutrition.calories.estimate, 1.0
        )
        nutrition.atwater_relative_error = round(relative_error, 4)
        nutrition.atwater_consistent = relative_error <= 0.20

        notes = [
            "Nilai dasar adalah komposisi per 100 g; ukuran porsi dan recipe variability memperlebar rentang.",
            "Modifier adalah jumlah tambahan per serving sebelum eaten_fraction diterapkan.",
        ]
        if not food["exact_food_match"]:
            notes.append("Nama makanan tidak memiliki baris tepat; prior memakai pangan analog TKPI.")
        journal = ConfirmedMealTotal(
            time=request.meal_time,
            calories_kcal=nutrition.calories.estimate,
            carbohydrate_g=nutrition.carbohydrate.estimate,
            protein_g=nutrition.protein.estimate,
            fat_g=nutrition.fat.estimate,
            sugar_g=None,
            fiber_g=None,
            provenance=InputProvenance(
                source="food_cv",
                confirmed_by_user=True,
                source_version=self.version,
            ),
        )
        return FoodConfirmResponse(
            request_id=str(uuid.uuid4()),
            analysis_request_id=request.analysis_request_id,
            selected_label=label,
            display_name=str(food["display_name"]),
            portion_mass=nutrition.mass,
            nutrition=nutrition,
            basis=FoodNutritionBasis(
                catalog_version=self.version,
                source_name=str(self.catalog["source"]["name"]),
                source_url=str(self.catalog["source"]["url"]),
                source_year=int(self.catalog["source"]["year"]),
                basis_food=str(template["basis_food"]),
                exact_food_match=bool(food["exact_food_match"]),
                portion_method=portion_method,
                recipe_relative_uncertainty=uncertainty,
                notes=notes,
            ),
            journal_meal=journal,
            model_versions={**model_versions, "nutrition": self.version},
            warnings=[
                "Estimasi ini cukup untuk jurnal MVP setelah konfirmasi, bukan untuk keputusan klinis.",
                "Gunakan berat terukur dan isi modifier untuk mempersempit kesalahan; rentang tetap lebih penting daripada angka titik.",
                "Jangan gunakan untuk dosis insulin atau menggantikan penilaian dietisien.",
            ],
        )
