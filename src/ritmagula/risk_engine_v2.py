"""Calibrated ensemble risk inference over two quality-weighted seven-day windows."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import conformal_prediction_set, softmax
from .risk_features import RISK_FEATURE_NAMES, assess_window, extract_window_features, feature_vector, split_windows
from .schemas import RiskFactorV2, RiskRequestV2, RiskResponseV2


CLASS_NAMES = ["normal", "prediabetes", "diabetes_range"]


class RiskArtifactError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class _RiskSession:
    def __init__(self, path: Path):
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover
            raise RiskArtifactError("onnxruntime is required for risk inference") from exc
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        try:
            self.session = ort.InferenceSession(
                str(path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise RiskArtifactError(f"cannot load ONNX risk model: {path.name}") from exc
        self.input_name = self.session.get_inputs()[0].name

    def predict_proba(self, vector: np.ndarray) -> np.ndarray:
        outputs = self.session.run(None, {self.input_name: vector})
        for output in reversed(outputs):
            if isinstance(output, list) and output and isinstance(output[0], dict):
                mapping = output[0]
                values = np.asarray([mapping.get(index, mapping.get(str(index), 0.0)) for index in range(3)])
                if np.isclose(values.sum(), 1, atol=1e-4):
                    return values.astype(np.float64)
            array = np.asarray(output)
            if array.ndim >= 2 and array.shape[-1] == 3:
                values = array.reshape(-1, 3)[0].astype(np.float64)
                if np.all(values >= 0) and np.isclose(values.sum(), 1, atol=1e-3):
                    return values
                return softmax(values)
        raise RiskArtifactError("ONNX model does not expose three-class probabilities")


class RiskEngineV2:
    def __init__(self, artifact_dir: str | Path):
        self.root = Path(artifact_dir)
        try:
            self.manifest: dict[str, Any] = json.loads(
                (self.root / "manifest.json").read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise RiskArtifactError("cannot read risk model manifest") from exc
        self._validate()
        self.sessions = [
            _RiskSession(self.root / descriptor["path"])
            for descriptor in self.manifest["files"]["ensemble"]
        ]

    def _validate(self) -> None:
        if self.manifest.get("schema_version") != 2:
            raise RiskArtifactError("unsupported risk artifact schema")
        if self.manifest.get("synthetic") is not False:
            raise RiskArtifactError("synthetic risk artifacts are prohibited")
        if self.manifest.get("clinical_use_allowed") is not False:
            raise RiskArtifactError("clinical use must remain disabled")
        if self.manifest.get("feature_names") != RISK_FEATURE_NAMES:
            raise RiskArtifactError("risk feature contract mismatch")
        if self.manifest.get("class_names") != CLASS_NAMES:
            raise RiskArtifactError("risk class contract mismatch")
        if not self.manifest.get("dataset_manifests"):
            raise RiskArtifactError("risk artifact lacks real-dataset provenance")
        descriptors = self.manifest.get("files", {}).get("ensemble", [])
        if not descriptors:
            raise RiskArtifactError("risk ensemble is empty")
        for descriptor in descriptors:
            path = self.root / descriptor["path"]
            if not path.is_file() or _sha256(path) != descriptor["sha256"]:
                raise RiskArtifactError(f"missing or corrupt risk artifact: {path.name}")
        temperature = float(self.manifest["calibration"]["temperature"])
        if not math.isfinite(temperature) or temperature <= 0:
            raise RiskArtifactError("invalid calibration temperature")

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "model_versions": self.manifest["model_versions"],
            "selected_model": self.manifest["selected_model"],
            "clinical_use_allowed": False,
            "release_gates": self.manifest.get("release_gates", {}),
            "promoted": bool(self.manifest.get("promoted_for_research_api", False)),
            "dataset_manifests": self.manifest["dataset_manifests"],
        }

    def _window_logits(self, vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        probabilities = np.stack([session.predict_proba(vector) for session in self.sessions])
        raw_logits = np.log(np.clip(probabilities, 1e-12, 1))
        temperature = float(self.manifest["calibration"]["temperature"])
        calibrated_logits = raw_logits / temperature
        return np.mean(calibrated_logits, axis=0), probabilities

    def _explain(self, features: dict[str, float]) -> list[RiskFactorV2]:
        explanation = self.manifest.get("explanation", {})
        effects = explanation.get("linearized_effect", {})
        reference = explanation.get("reference", {})
        descriptions = explanation.get("descriptions", {})
        contributions: list[tuple[str, float]] = []
        for name in RISK_FEATURE_NAMES:
            value = features.get(name, float("nan"))
            if math.isfinite(value) and name in effects:
                contributions.append((name, float(effects[name]) * (value - float(reference.get(name, 0)))))
        contributions.sort(key=lambda item: abs(item[1]), reverse=True)
        return [
            RiskFactorV2(
                feature=name,
                direction="increases" if contribution >= 0 else "decreases",
                importance=round(abs(contribution), 6),
                description=descriptions.get(name, name.replace("_", " ")),
            )
            for name, contribution in contributions[:5]
        ]

    def predict(self, request: RiskRequestV2) -> RiskResponseV2:
        request_id = str(uuid.uuid4())
        quality = []
        usable: list[tuple[float, np.ndarray, np.ndarray, dict[str, float]]] = []
        for name, days in split_windows(request.days):
            window_quality = assess_window(days, name)
            quality.append(window_quality)
            if window_quality.usable:
                features = extract_window_features(request.profile, days)
                logits, seed_probabilities = self._window_logits(feature_vector(features))
                usable.append((window_quality.completeness, logits, seed_probabilities, features))
        warnings = [
            "Hasil adalah skrining riset, bukan diagnosis diabetes.",
            "Validasi pada NHANES tidak membuktikan validitas untuk populasi Indonesia.",
            "Konfirmasi dengan HbA1c atau glukosa plasma dan tenaga kesehatan bila diindikasikan.",
        ]
        failed_gates = [
            name
            for name, passed in self.manifest.get("release_gates", {}).items()
            if passed is False
        ]
        if failed_gates:
            warnings.append(
                "Artifact belum dipromosikan karena release gate gagal: "
                + ", ".join(sorted(failed_gates))
                + "."
            )
        if not usable:
            return RiskResponseV2(
                request_id=request_id,
                status="abstained",
                modality_quality=quality,
                abstention_reasons=["no_valid_seven_day_window"],
                uncertainty={"reason": "insufficient_joint_activity_and_confirmed_nutrition"},
                model_versions=self.manifest["model_versions"],
                recommendation="Lengkapi sekurangnya empat hari aktivitas dan tiga hari asupan terkonfirmasi dalam satu window tujuh hari.",
                warnings=warnings,
            )
        weights = np.asarray([item[0] for item in usable], dtype=np.float64)
        weights /= weights.sum()
        combined_logits = sum(weight * item[1] for weight, item in zip(weights, usable, strict=True))
        probabilities = softmax(combined_logits)
        quantile = float(self.manifest["calibration"]["conformal_quantile_90"])
        prediction_indices = conformal_prediction_set(probabilities, quantile)
        prediction_set = [CLASS_NAMES[index] for index in prediction_indices]
        dysglycemia = float(probabilities[1] + probabilities[2])
        thresholds = self.manifest["thresholds"]
        if len(prediction_set) > 1:
            risk_level = "tidak_pasti"
        elif dysglycemia >= float(thresholds["high"]):
            risk_level = "tinggi"
        elif dysglycemia >= float(thresholds["elevated"]):
            risk_level = "meningkat"
        else:
            risk_level = "lebih_rendah"
        seed_dysglycemia = np.concatenate(
            [item[2][:, 1:].sum(axis=1) for item in usable]
        )
        entropy = float(-np.sum(probabilities * np.log(np.clip(probabilities, 1e-12, 1))))
        # Aggregate explanation features with the same window-quality weights.
        explanation_features = {
            name: float(
                np.nansum(
                    [weight * item[3][name] for weight, item in zip(weights, usable, strict=True)]
                )
            )
            for name in RISK_FEATURE_NAMES
        }
        return RiskResponseV2(
            request_id=request_id,
            status="ok",
            class_probabilities={
                name: round(float(probabilities[index]), 6) for index, name in enumerate(CLASS_NAMES)
            },
            dysglycemia_probability=round(dysglycemia, 6),
            conformal_prediction_set=prediction_set,
            risk_level=risk_level,
            modality_quality=quality,
            driving_factors=self._explain(explanation_features),
            uncertainty={
                "predictive_entropy": round(entropy, 6),
                "ensemble_dysglycemia_std": round(float(np.std(seed_dysglycemia)), 6),
                "conformal_target_coverage": 0.90,
                "multiple_labels_in_prediction_set": len(prediction_set) > 1,
            },
            model_versions=self.manifest["model_versions"],
            recommendation=(
                "Tawarkan pemeriksaan HbA1c atau glukosa plasma melalui tenaga kesehatan."
                if risk_level in {"meningkat", "tinggi"}
                else "Pertahankan pola sehat dan ikuti skrining rutin; skor rendah tidak menyingkirkan diabetes."
            ),
            warnings=warnings,
        )
