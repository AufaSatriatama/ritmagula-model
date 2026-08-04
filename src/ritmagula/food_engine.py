"""ONNX Runtime food inference with uncertainty and abstention."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .food_quality import DecodedImage
from .schemas import (
    BoundingBox,
    FoodAnalyzeResponse,
    FoodCandidate,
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
        while chunk := handle.read(8 * 1024 * 1024):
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

    def run(self, tensor: np.ndarray) -> list[np.ndarray]:
        return self.session.run(None, {self.input_name: tensor})


class FoodEngine:
    def __init__(self, artifact_dir: str | Path):
        self.root = Path(artifact_dir)
        manifest_path = self.root / "manifest.json"
        try:
            self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise FoodArtifactError(f"cannot read food model manifest: {manifest_path}") from exc
        self._validate_manifest()
        files = self.manifest["files"]
        promotion = self.manifest.get("promotion", {})
        self.segmenter = self._optional_session(files.get("segmenter")) if promotion.get("segmenter") else None
        self.recognizer = self._optional_session(files.get("recognizer")) if promotion.get("recognizer") else None
        nutrition_files = files.get("nutrition_ensemble", []) if promotion.get("nutrition") else []
        self.nutrition = [self._session(item) for item in nutrition_files]
        if not self.recognizer and not self.segmenter:
            raise FoodArtifactError(
                "food artifact has no promoted food-presence/recognition model; "
                "nutrition-only serving is unsafe"
            )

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
                path = self.root / descriptor["path"]
                if not path.is_file():
                    raise FoodArtifactError(f"food artifact file missing: {path.name}")
                if _sha256(path) != descriptor["sha256"]:
                    raise FoodArtifactError(f"food artifact checksum mismatch: {path.name}")

    def _session(self, descriptor: dict[str, Any]) -> _OnnxSession:
        return _OnnxSession(self.root / descriptor["path"])

    def _optional_session(self, descriptor: dict[str, Any] | None) -> _OnnxSession | None:
        return None if descriptor is None else self._session(descriptor)

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "model_versions": self.manifest["model_versions"],
            "clinical_use_allowed": False,
            "promotion": self.manifest.get("promotion", {}),
            "dataset_manifests": self.manifest["dataset_manifests"],
        }

    def _preprocess(self, image: Image.Image, task: str) -> np.ndarray:
        config = self.manifest["preprocessing"][task]
        height, width = config["size"]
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
        output = np.asarray(self.segmenter.run(self._preprocess(decoded.image, "segmenter"))[0])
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
        logits = np.asarray(self.recognizer.run(self._preprocess(image, "recognizer"))[0]).reshape(-1)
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
        tensor = self._preprocess(image, "nutrition")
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
        if not decoded.quality.passed:
            return FoodAnalyzeResponse(
                request_id=request_id,
                status="abstained",
                quality=decoded.quality,
                model_versions=self.manifest["model_versions"],
                abstention_reasons=decoded.quality.flags,
                warnings=warnings,
            )
        mask, box = self._segment(decoded)
        if mask is not None:
            foreground_fraction = float(np.mean(mask))
            if foreground_fraction < 0.01 or box is None:
                return FoodAnalyzeResponse(
                    request_id=request_id,
                    status="abstained",
                    quality=decoded.quality,
                    mask=encode_binary_mask_rle(mask),
                    model_versions=self.manifest["model_versions"],
                    abstention_reasons=["no_food_region_detected"],
                    warnings=warnings,
                )
        crop = decoded.image.crop((box.x_min, box.y_min, box.x_max, box.y_max)) if box else decoded.image
        candidates, unknown = self._recognize(crop)
        nutrition = self._predict_nutrition(crop, plate_diameter_cm)
        reasons: list[str] = []
        if unknown:
            reasons.append("unknown_food")
        if self.segmenter is None:
            reasons.append("segmenter_not_promoted")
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
            model_versions=self.manifest["model_versions"],
            abstention_reasons=reasons,
            warnings=warnings,
        )
