"""ONNX Runtime food inference with uncertainty and abstention."""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .food_quality import DecodedImage
from .mvp_food import FoodMvpEstimator, FoodProfileError
from .schemas import (
    BoundingBox,
    FoodAnalyzeResponse,
    FoodCandidate,
    FoodConfirmResponse,
    FoodConfirmationRequest,
    MaskRLE,
    NumericInterval,
    NutritionPrediction,
)


TARGET_NAMES = ["mass", "calories", "carbohydrate", "protein", "fat"]
TARGET_UNITS = ["g", "kcal", "g", "g", "g"]


class FoodArtifactError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _softmax(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float64)
    shifted = values - np.max(values)
    exponent = np.exp(shifted)
    return exponent / np.sum(exponent)


def encode_binary_mask_rle(mask: np.ndarray) -> MaskRLE:
    """Encode a binary mask in documented row-major alternating-run format."""
    flat = np.asarray(mask, dtype=np.uint8).reshape(-1)
    counts: list[int] = []
    current = 0
    run = 0
    for value in flat:
        bit = int(value != 0)
        if bit == current:
            run += 1
        else:
            counts.append(run)
            run = 1
            current = bit
    counts.append(run)
    return MaskRLE(size=(int(mask.shape[0]), int(mask.shape[1])), counts=counts)


class _OnnxSession:
    def __init__(self, path: Path):
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - environment diagnostic
            raise FoodArtifactError("onnxruntime is required for food inference") from exc
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.enable_mem_pattern = True
        try:
            self.session = ort.InferenceSession(
                str(path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise FoodArtifactError(f"cannot load ONNX artifact: {path.name}") from exc
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape

    def run(self, tensor: np.ndarray) -> list[np.ndarray]:
        return self.session.run(None, {self.input_name: tensor})


class FoodEngine:
    def __init__(self, artifact_dir: str | Path, *, mode: str | None = None):
        self.root = Path(artifact_dir)
        self.mode = mode or os.getenv("RITMAGULA_FOOD_MODE", "strict_research").strip().lower()
        if self.mode not in {"strict_research", "mvp_assist"}:
            raise FoodArtifactError("RITMAGULA_FOOD_MODE must be strict_research or mvp_assist")
        manifest_path = self.root / "manifest.json"
        try:
            self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise FoodArtifactError(f"cannot read food model manifest: {manifest_path}") from exc
        self._validate_manifest()
        files = self.manifest["files"]
        promotion = self.manifest.get("promotion", {})
        self.mvp_estimator: FoodMvpEstimator | None = None
        if self.mode == "mvp_assist":
            self.recognizer = self._optional_session(files.get("recognizer"))
            use_segmenter = os.getenv("RITMAGULA_MVP_USE_SEGMENTER", "true").lower() in {
                "1",
                "true",
                "yes",
            }
            segmenter_descriptor = (
                files.get("mvp_segmenter")
                or files.get("segmenter")
                or self.manifest.get("segmentation_experiment", {}).get("artifact")
            )
            self.segmenter = (
                self._optional_experimental_session(segmenter_descriptor) if use_segmenter else None
            )
            self.nutrition = []
            catalog_descriptor = files.get("mvp_nutrition_catalog")
            catalog_path = (
                self._descriptor_path(catalog_descriptor) if catalog_descriptor else None
            )
            self.mvp_estimator = FoodMvpEstimator(catalog_path)
            if self.recognizer is None:
                raise FoodArtifactError("MVP assist requires the real-data food recognizer artifact")
        else:
            self.segmenter = (
                self._optional_session(files.get("segmenter")) if promotion.get("segmenter") else None
            )
            self.recognizer = (
                self._optional_session(files.get("recognizer")) if promotion.get("recognizer") else None
            )
            nutrition_files = files.get("nutrition_ensemble", []) if promotion.get("nutrition") else []
            self.nutrition = [self._session(item) for item in nutrition_files]
            if not self.recognizer and not self.segmenter:
                raise FoodArtifactError(
                    "food artifact has no promoted food-presence/recognition model; "
                    "nutrition-only serving is unsafe"
                )

    def _descriptor_path(self, descriptor: dict[str, Any]) -> Path:
        return self.root / str(descriptor["path"]).replace("\\", "/")

    def _validate_manifest(self) -> None:
        if self.manifest.get("schema_version") != 2:
            raise FoodArtifactError("unsupported food artifact schema")
        if self.manifest.get("synthetic") is not False:
            raise FoodArtifactError("synthetic food artifacts are prohibited")
        if self.manifest.get("clinical_use_allowed") is not False:
            raise FoodArtifactError("clinical use must remain disabled")
        if not self.manifest.get("dataset_manifests"):
            raise FoodArtifactError("food model lacks dataset provenance")
        for entry in self.manifest.get("files", {}).values():
            entries = entry if isinstance(entry, list) else [entry]
            for descriptor in entries:
                if descriptor is None:
                    continue
                path = self._descriptor_path(descriptor)
                if not path.is_file():
                    raise FoodArtifactError(f"food artifact file missing: {path.name}")
                if _sha256(path) != descriptor["sha256"]:
                    raise FoodArtifactError(f"food artifact checksum mismatch: {path.name}")

    def _session(self, descriptor: dict[str, Any]) -> _OnnxSession:
        return _OnnxSession(self._descriptor_path(descriptor))

    def _optional_session(self, descriptor: dict[str, Any] | None) -> _OnnxSession | None:
        return None if descriptor is None else self._session(descriptor)

    def _optional_experimental_session(
        self, descriptor: dict[str, Any] | None
    ) -> _OnnxSession | None:
        if descriptor is None:
            return None
        path = self._descriptor_path(descriptor)
        if not path.is_file():
            return None
        if _sha256(path) != descriptor.get("sha256"):
            raise FoodArtifactError(f"experimental artifact checksum mismatch: {path.name}")
        return _OnnxSession(path)

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "model_versions": self._active_model_versions(),
            "clinical_use_allowed": False,
            "serving_mode": self.mode,
            "evidence_grade": (
                "experimental_assist" if self.mode == "mvp_assist" else "research_promoted"
            ),
            "promotion": self.manifest.get("promotion", {}),
            "release_gates": {
                "segmenter": self.manifest.get("segmentation_experiment", {}).get(
                    "release_gates", {}
                ),
                "recognizer": self.manifest.get("evaluation", {}).get("release_gates", {}),
                "nutrition": self.manifest.get("evaluation", {})
                .get("nutrition_calibration_iterations", {})
                .get("calibration_proxy_gates", {}),
            },
            "dataset_manifests": self.manifest["dataset_manifests"],
            "nutrition_profile": (
                self.mvp_estimator.public_catalog() if self.mvp_estimator is not None else None
            ),
        }

    def _active_model_versions(self) -> dict[str, str]:
        if getattr(self, "mode", "strict_research") == "mvp_assist":
            return {
                "segmenter": (
                    "segformer-b0-uec-calibration-assist-1.0.0"
                    if self.segmenter is not None
                    else "unavailable"
                ),
                "recognizer": (
                    f"{self.manifest.get('model_versions', {}).get('recognizer', 'unavailable')}-experimental-assist"
                    if self.recognizer is not None
                    else "unavailable"
                ),
                "nutrition": self.mvp_estimator.version if self.mvp_estimator else "unavailable",
            }
        promotion = self.manifest.get("promotion", {})
        versions = self.manifest.get("model_versions", {})
        return {
            component: str(versions.get(component, "unavailable"))
            if promotion.get(component, False)
            else "not_promoted"
            for component in ("segmenter", "recognizer", "nutrition")
        }

    def _preprocess(
        self,
        image: Image.Image,
        task: str,
        session: _OnnxSession | None = None,
    ) -> np.ndarray:
        config = self.manifest["preprocessing"][task]
        height, width = config["size"]
        if session is not None and len(session.input_shape) == 4:
            model_height, model_width = session.input_shape[2:]
            if isinstance(model_height, int) and isinstance(model_width, int):
                height, width = model_height, model_width
        resize_shorter = config.get("resize_shorter")
        if resize_shorter:
            scale = float(resize_shorter) / min(image.size)
            resized = image.resize(
                (round(image.width * scale), round(image.height * scale)),
                Image.Resampling.BILINEAR,
            )
            left = max((resized.width - width) // 2, 0)
            top = max((resized.height - height) // 2, 0)
            resized = resized.crop((left, top, left + width, top + height))
        else:
            resized = image.resize((width, height), Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.asarray(config["mean"], dtype=np.float32)
        std = np.asarray(config["std"], dtype=np.float32)
        array = (array - mean) / std
        return np.transpose(array, (2, 0, 1))[None, ...].astype(np.float32)

    def _segment(self, decoded: DecodedImage) -> tuple[np.ndarray | None, BoundingBox | None]:
        if self.segmenter is None:
            return None, None
        tensor = self._preprocess(decoded.image, "segmenter", self.segmenter)
        output = np.asarray(self.segmenter.run(tensor)[0])
        config = self.manifest["preprocessing"]["segmenter"]
        if config.get("horizontal_flip_tta", False):
            flipped = np.asarray(self.segmenter.run(tensor[:, :, :, ::-1].copy())[0])
            output = (output + flipped[:, :, :, ::-1]) / 2
        if output.ndim != 4:
            raise FoodArtifactError("segmenter output must be NCHW logits")
        mask_small = np.argmax(output[0], axis=0) != 0
        mask_image = Image.fromarray(mask_small.astype(np.uint8) * 255).resize(
            decoded.image.size,
            Image.Resampling.NEAREST,
        )
        mask = np.asarray(mask_image) > 0
        rows, cols = np.where(mask)
        if not len(rows):
            return mask, None
        box = BoundingBox(
            x_min=int(cols.min()),
            y_min=int(rows.min()),
            x_max=int(cols.max()) + 1,
            y_max=int(rows.max()) + 1,
        )
        return mask, box

    def _recognize(self, image: Image.Image) -> tuple[list[FoodCandidate], bool]:
        if self.recognizer is None:
            return [], True
        logits = np.asarray(
            self.recognizer.run(self._preprocess(image, "recognizer", self.recognizer))[0]
        ).reshape(-1)
        temperature = float(self.manifest["calibration"].get("recognition_temperature", 1.0))
        probabilities = _softmax(logits / temperature)
        classes = self.manifest["classes"]
        if len(classes) != len(probabilities):
            raise FoodArtifactError("recognizer class count does not match output")
        order = np.argsort(probabilities)[::-1][:3]
        candidates = [
            FoodCandidate(label=classes[int(index)], probability=round(float(probabilities[index]), 6))
            for index in order
        ]
        max_probability = float(probabilities[order[0]])
        entropy = float(-np.sum(probabilities * np.log(np.maximum(probabilities, 1e-12))))
        unknown = (
            max_probability < float(self.manifest["calibration"]["unknown_probability_threshold"])
            or entropy > float(self.manifest["calibration"]["unknown_entropy_threshold"])
        )
        return candidates, unknown

    def _predict_nutrition(self, image: Image.Image, plate_diameter_cm: float | None) -> NutritionPrediction | None:
        if not self.nutrition:
            return None
        tensor = self._preprocess(image, "nutrition", self.nutrition[0])
        means: list[np.ndarray] = []
        variances: list[np.ndarray] = []
        for session in self.nutrition:
            output = np.asarray(session.run(tensor)[0]).reshape(-1)
            if output.size != 10:
                raise FoodArtifactError("nutrition output must contain five means and five log-variances")
            mu = output[:5].astype(np.float64)
            log_variance = np.clip(output[5:], -10, 8)
            scale_factor = 1.0
            if plate_diameter_cm is not None:
                reference = float(self.manifest["calibration"].get("reference_plate_diameter_cm", 25.0))
                # Area-based weak scale prior, bounded to prevent catastrophic extrapolation.
                scale_factor = float(np.clip((plate_diameter_cm / reference) ** 2, 0.5, 2.0))
            natural_mean = np.maximum(np.expm1(mu), 0) * scale_factor
            # Delta-method conversion of log-space aleatoric variance.
            natural_var = np.exp(log_variance) * np.exp(2 * mu) * (scale_factor**2)
            means.append(natural_mean)
            variances.append(natural_var)
        ensemble = np.stack(means)
        mean = np.mean(ensemble, axis=0)
        total_var = np.mean(np.stack(variances), axis=0) + np.var(ensemble, axis=0, ddof=0)
        interval_scale = np.asarray(
            self.manifest["calibration"].get("nutrition_interval_scale", [1, 1, 1, 1, 1]),
            dtype=np.float64,
        )
        half_width = 1.644854 * np.sqrt(np.maximum(total_var, 1e-8)) * interval_scale
        fields: dict[str, NumericInterval] = {}
        for index, (name, unit) in enumerate(zip(TARGET_NAMES, TARGET_UNITS, strict=True)):
            estimate = float(mean[index])
            fields[name] = NumericInterval(
                estimate=round(estimate, 3),
                lower_90=round(max(estimate - float(half_width[index]), 0), 3),
                upper_90=round(estimate + float(half_width[index]), 3),
                unit=unit,
            )
        atwater = 4 * fields["carbohydrate"].estimate + 4 * fields["protein"].estimate + 9 * fields["fat"].estimate
        calorie = fields["calories"].estimate
        relative_error = abs(calorie - atwater) / max(calorie, 1.0)
        return NutritionPrediction(
            **fields,
            atwater_calories=round(atwater, 3),
            atwater_relative_error=round(relative_error, 4),
            atwater_consistent=relative_error <= 0.20,
        )

    def analyze(self, decoded: DecodedImage, plate_diameter_cm: float | None = None) -> FoodAnalyzeResponse:
        request_id = str(uuid.uuid4())
        warnings = [
            "Estimasi visual bukan pengukuran laboratorium dan wajib dikonfirmasi pengguna.",
            "Foto tunggal tidak menentukan diagnosis atau risiko diabetes.",
        ]
        warnings.extend(str(item) for item in self.manifest.get("warnings", []))
        if self.mode == "mvp_assist":
            warnings.extend(
                [
                    "Recognizer dan segmenter adalah candidate generators eksperimental, bukan model promoted.",
                    "Nutrisi tidak dihitung dari foto; pengguna harus memilih label, porsi, dan modifier pada endpoint confirm.",
                ]
            )
        if not decoded.quality.passed:
            return FoodAnalyzeResponse(
                request_id=request_id,
                status="abstained",
                quality=decoded.quality,
                model_versions=self._active_model_versions(),
                abstention_reasons=decoded.quality.flags,
                warnings=warnings,
                usage_mode=self.mode,
                evidence_grade=(
                    "experimental_assist" if self.mode == "mvp_assist" else "research_promoted"
                ),
                nutrition_profile_version=(
                    self.mvp_estimator.version if self.mvp_estimator is not None else None
                ),
            )
        reasons: list[str] = []
        mask, box = self._segment(decoded)
        if mask is not None:
            foreground_fraction = float(np.mean(mask))
            if foreground_fraction < 0.01 or box is None:
                if self.mode == "strict_research":
                    return FoodAnalyzeResponse(
                        request_id=request_id,
                        status="abstained",
                        quality=decoded.quality,
                        mask=encode_binary_mask_rle(mask),
                        model_versions=self._active_model_versions(),
                        abstention_reasons=["no_food_region_detected"],
                        warnings=warnings,
                    )
                reasons.append("experimental_segmenter_no_region_using_full_image")
                box = None
        crop = decoded.image.crop((box.x_min, box.y_min, box.x_max, box.y_max)) if box else decoded.image
        candidates, unknown = self._recognize(crop)
        nutrition = self._predict_nutrition(crop, plate_diameter_cm)
        if unknown:
            reasons.append("unknown_food")
        suggestions = []
        questions = []
        if self.mode == "mvp_assist":
            reasons.append("user_confirmation_required")
            if self.segmenter is None:
                reasons.append("experimental_segmenter_unavailable")
            if candidates and self.mvp_estimator is not None:
                suggestions = self.mvp_estimator.portion_suggestions(candidates[0].label)
                questions = self.mvp_estimator.confirmation_questions(candidates[0].label)
            nutrition = None
            status = "partial"
        else:
            if self.segmenter is None:
                reasons.append("segmenter_not_promoted")
            if self.recognizer is None:
                reasons.append("recognizer_not_promoted")
            if nutrition is None:
                reasons.append("nutrition_model_not_promoted")
            status = "ok" if not reasons else "partial"
        return FoodAnalyzeResponse(
            request_id=request_id,
            status=status,
            quality=decoded.quality,
            mask=encode_binary_mask_rle(mask) if mask is not None else None,
            bounding_box=box,
            candidates=candidates,
            unknown_food=unknown,
            nutrition=nutrition,
            model_versions=self._active_model_versions(),
            abstention_reasons=reasons,
            warnings=warnings,
            usage_mode=self.mode,
            evidence_grade=(
                "experimental_assist" if self.mode == "mvp_assist" else "research_promoted"
            ),
            portion_suggestions=suggestions,
            confirmation_questions=questions,
            nutrition_profile_version=(
                self.mvp_estimator.version if self.mvp_estimator is not None else None
            ),
        )

    def mvp_catalog(self) -> dict[str, Any]:
        if self.mvp_estimator is None:
            raise FoodProfileError("MVP assist mode is not enabled")
        return self.mvp_estimator.public_catalog()

    def confirm_mvp(self, request: FoodConfirmationRequest) -> FoodConfirmResponse:
        if self.mvp_estimator is None:
            raise FoodProfileError("MVP assist mode is not enabled")
        return self.mvp_estimator.estimate(request, model_versions=self._active_model_versions())
