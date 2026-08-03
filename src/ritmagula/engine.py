from __future__ import annotations

import json
import math
import uuid
from pathlib import Path
from typing import Any

from .features import FEATURE_LABELS, FEATURE_NAMES, assess_quality, extract_features
from .schemas import Factor, RiskRequest, RiskResponse


class ModelArtifactError(RuntimeError):
    pass


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


class RiskEngine:
    def __init__(self, artifact: dict[str, Any], source_path: Path | None = None):
        self.artifact = artifact
        self.source_path = source_path
        self._validate()

    @classmethod
    def from_path(cls, path: str | Path) -> "RiskEngine":
        model_path = Path(path)
        try:
            artifact = json.loads(model_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelArtifactError(f"cannot load model artifact: {model_path}") from exc
        return cls(artifact, model_path)

    def _validate(self) -> None:
        if self.artifact.get("schema_version") != 1:
            raise ModelArtifactError("unsupported artifact schema_version")
        if self.artifact.get("feature_names") != FEATURE_NAMES:
            raise ModelArtifactError("artifact feature contract does not match runtime")
        expected = len(FEATURE_NAMES)
        vectors = [
            self.artifact.get("preprocessing", {}).get("imputer_median", []),
            self.artifact.get("preprocessing", {}).get("mean", []),
            self.artifact.get("preprocessing", {}).get("scale", []),
            self.artifact.get("model", {}).get("coefficients", []),
        ]
        if any(len(vector) != expected for vector in vectors):
            raise ModelArtifactError("artifact parameter vector has invalid length")
        if any(float(scale) <= 0 for scale in vectors[2]):
            raise ModelArtifactError("artifact scale values must be positive")
        if float(self.artifact.get("calibration", {}).get("coefficient", 0)) <= 0:
            raise ModelArtifactError("artifact calibration coefficient must be positive")
        thresholds = self.artifact.get("thresholds", {})
        if not 0 < float(thresholds.get("screen_positive", 0)) < 1:
            raise ModelArtifactError("screening threshold must fall inside (0, 1)")

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "model_version": self.artifact["model_version"],
            "mode": self.artifact["mode"],
            "clinical_use_allowed": self.artifact["clinical_use_allowed"],
            "intended_use": self.artifact["intended_use"],
            "feature_count": len(self.artifact["feature_names"]),
            "evaluation_summary": self.artifact.get("evaluation_summary", {}),
            "release_gates": self.artifact.get("release_gates", {}),
        }

    def _score(self, features: dict[str, float | None]) -> tuple[float, list[float]]:
        preprocessing = self.artifact["preprocessing"]
        coefficients = self.artifact["model"]["coefficients"]
        standardized: list[float] = []
        for index, name in enumerate(FEATURE_NAMES):
            value = features[name]
            if value is None:
                value = float(preprocessing["imputer_median"][index])
            standardized.append(
                (float(value) - float(preprocessing["mean"][index]))
                / float(preprocessing["scale"][index])
            )
        raw_logit = float(self.artifact["model"]["intercept"]) + sum(
            float(coefficient) * value
            for coefficient, value in zip(coefficients, standardized, strict=True)
        )
        calibration = self.artifact["calibration"]
        calibrated_logit = (
            float(calibration["intercept"])
            + float(calibration["coefficient"]) * raw_logit
        )
        probability = _sigmoid(calibrated_logit)
        contribution_scale = float(calibration["coefficient"])
        contributions = [
            contribution_scale * float(coefficient) * value
            for coefficient, value in zip(coefficients, standardized, strict=True)
        ]
        return probability, contributions

    def _factors(
        self,
        features: dict[str, float | None],
        contributions: list[float],
    ) -> tuple[list[Factor], list[Factor]]:
        items = [
            Factor(
                feature=name,
                label=FEATURE_LABELS[name],
                value=None if features[name] is None else round(float(features[name]), 3),
                contribution_log_odds=round(float(contribution), 4),
            )
            for name, contribution in zip(FEATURE_NAMES, contributions, strict=True)
            if name != "data_completeness"
        ]
        risk = sorted(
            (item for item in items if item.contribution_log_odds > 0.02),
            key=lambda item: item.contribution_log_odds,
            reverse=True,
        )[:3]
        protective = sorted(
            (item for item in items if item.contribution_log_odds < -0.02),
            key=lambda item: item.contribution_log_odds,
        )[:3]
        return risk, protective

    def predict(self, request: RiskRequest) -> RiskResponse:
        quality = assess_quality(request)
        request_id = str(uuid.uuid4())
        mode = str(self.artifact["mode"])
        version = str(self.artifact["model_version"])
        clinical_allowed = bool(self.artifact["clinical_use_allowed"])
        base_warnings = [
            "Hasil ini adalah skrining risiko, bukan diagnosis diabetes.",
            "Diagnosis memerlukan pemeriksaan laboratorium dan penilaian tenaga kesehatan.",
        ]
        if not clinical_allowed:
            base_warnings.insert(
                0,
                "Artifact ini belum diizinkan untuk penggunaan klinis atau pengambilan keputusan kesehatan.",
            )
        if not quality.passed:
            return RiskResponse(
                request_id=request_id,
                status="insufficient_data",
                model_version=version,
                model_mode=mode,
                clinical_use_allowed=clinical_allowed,
                quality=quality,
                recommendation="Lanjutkan pengumpulan data sesuai tindakan yang disarankan; skor risiko tidak dihitung.",
                warnings=base_warnings,
            )

        features = extract_features(request, quality)
        probability, contributions = self._score(features)
        thresholds = self.artifact["thresholds"]
        screen_threshold = float(thresholds["screen_positive"])
        lower_max = float(thresholds["lower_risk_max"])
        if probability >= screen_threshold:
            risk_level = "tinggi"
            recommendation = (
                "Tawarkan pemeriksaan HbA1c atau glukosa plasma melalui tenaga kesehatan; "
                "jangan menetapkan diagnosis dari skor aplikasi."
            )
        elif probability >= lower_max:
            risk_level = "meningkat"
            recommendation = (
                "Pertimbangkan pemeriksaan faktor risiko dan tes glukosa sesuai penilaian tenaga kesehatan."
            )
        else:
            risk_level = "lebih_rendah"
            recommendation = (
                "Pertahankan pola sehat dan ikuti skrining rutin yang direkomendasikan; "
                "skor rendah tidak menyingkirkan diabetes."
            )
        risk_factors, protective = self._factors(features, contributions)
        return RiskResponse(
            request_id=request_id,
            status="ok",
            model_version=version,
            model_mode=mode,
            clinical_use_allowed=clinical_allowed,
            quality=quality,
            risk_probability=round(probability, 6),
            risk_level=risk_level,
            threshold_used=round(screen_threshold, 6),
            main_risk_factors=risk_factors,
            protective_factors=protective,
            recommendation=recommendation,
            warnings=base_warnings,
        )

