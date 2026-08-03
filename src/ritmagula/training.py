from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .features import FEATURE_NAMES


@dataclass(frozen=True)
class Dataset:
    participant_ids: np.ndarray
    features: np.ndarray
    labels: np.ndarray
    sex: np.ndarray
    age_band: np.ndarray


def load_feature_csv(path: Path) -> Dataset:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"participant_id", "label", *FEATURE_NAMES}
    missing = required - set(rows[0] if rows else {})
    if missing:
        raise ValueError(f"dataset is missing columns: {sorted(missing)}")
    if not rows:
        raise ValueError("dataset is empty")

    def numeric(value: str) -> float:
        value = value.strip()
        return float(value) if value else float("nan")

    x = np.asarray([[numeric(row[name]) for name in FEATURE_NAMES] for row in rows], dtype=float)
    y = np.asarray([int(row["label"]) for row in rows], dtype=int)
    if not set(np.unique(y)).issubset({0, 1}) or len(np.unique(y)) != 2:
        raise ValueError("label must contain both binary classes 0 and 1")
    ids = np.asarray([row["participant_id"] for row in rows], dtype=str)
    if any(not value for value in ids):
        raise ValueError("participant_id cannot be blank")
    sex = np.asarray([row.get("sex", "unknown") or "unknown" for row in rows], dtype=str)
    age_band = np.asarray([row.get("age_band", "unknown") or "unknown" for row in rows], dtype=str)
    return Dataset(ids, x, y, sex, age_band)


def group_split(participant_ids: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    groups = np.unique(participant_ids)
    if len(groups) < 30:
        raise ValueError("at least 30 unique participants are required for three-way splitting")
    rng = np.random.default_rng(seed)
    groups = groups.copy()
    rng.shuffle(groups)
    train_end = max(1, int(0.70 * len(groups)))
    calibration_end = max(train_end + 1, int(0.85 * len(groups)))
    train_groups = set(groups[:train_end])
    calibration_groups = set(groups[train_end:calibration_end])
    evaluation_groups = set(groups[calibration_end:])
    if train_groups & calibration_groups or train_groups & evaluation_groups or calibration_groups & evaluation_groups:
        raise RuntimeError("participant leakage detected between splits")
    train = np.asarray([value in train_groups for value in participant_ids])
    calibration = np.asarray([value in calibration_groups for value in participant_ids])
    evaluation = np.asarray([value in evaluation_groups for value in participant_ids])
    return train, calibration, evaluation


def fit_preprocessor(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    medians = np.nanmedian(x, axis=0)
    if np.isnan(medians).any():
        names = [FEATURE_NAMES[i] for i, value in enumerate(medians) if np.isnan(value)]
        raise ValueError(f"features contain no observed training values: {names}")
    imputed = np.where(np.isnan(x), medians, x)
    means = imputed.mean(axis=0)
    scales = imputed.std(axis=0)
    scales = np.where(scales < 1e-9, 1.0, scales)
    return medians, means, scales


def transform(x: np.ndarray, medians: np.ndarray, means: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return (np.where(np.isnan(x), medians, x) - means) / scales


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    result = np.empty_like(values)
    positive = values >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    result[~positive] = exp_values / (1.0 + exp_values)
    return result


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1.0, max_iter: int = 100) -> tuple[float, np.ndarray]:
    design = np.column_stack([np.ones(len(x)), x])
    beta = np.zeros(design.shape[1], dtype=float)
    penalty = np.eye(design.shape[1]) * l2
    penalty[0, 0] = 0.0
    for _ in range(max_iter):
        probability = sigmoid(design @ beta)
        gradient = design.T @ (probability - y) + penalty @ beta
        weights = np.clip(probability * (1.0 - probability), 1e-8, None)
        hessian = design.T @ (design * weights[:, None]) + penalty
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(hessian) @ gradient
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return float(beta[0]), beta[1:]


def roc_auc(y: np.ndarray, probability: np.ndarray) -> float:
    positives = int(y.sum())
    negatives = len(y) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(probability, kind="mergesort")
    ranks = np.empty(len(probability), dtype=float)
    sorted_p = probability[order]
    start = 0
    while start < len(sorted_p):
        end = start + 1
        while end < len(sorted_p) and sorted_p[end] == sorted_p[start]:
            end += 1
        average_rank = (start + 1 + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end
    rank_sum = ranks[y == 1].sum()
    return float((rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives))


def average_precision(y: np.ndarray, probability: np.ndarray) -> float:
    positives = int(y.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-probability, kind="mergesort")
    sorted_y = y[order]
    cumulative = np.cumsum(sorted_y)
    precision = cumulative / np.arange(1, len(y) + 1)
    return float((precision * sorted_y).sum() / positives)


def choose_threshold(y: np.ndarray, probability: np.ndarray, target_sensitivity: float = 0.80) -> float:
    candidates = np.unique(np.concatenate(([0.0], probability, [1.0])))
    best: tuple[float, float] | None = None
    for threshold in candidates:
        predicted = probability >= threshold
        tp = int(((predicted == 1) & (y == 1)).sum())
        fn = int(((predicted == 0) & (y == 1)).sum())
        tn = int(((predicted == 0) & (y == 0)).sum())
        fp = int(((predicted == 1) & (y == 0)).sum())
        sensitivity = tp / (tp + fn) if tp + fn else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        if sensitivity >= target_sensitivity:
            candidate = (specificity, float(threshold))
            if best is None or candidate > best:
                best = candidate
    return best[1] if best else 0.5


def classification_metrics(y: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, float | int]:
    predicted = probability >= threshold
    tp = int(((predicted == 1) & (y == 1)).sum())
    tn = int(((predicted == 0) & (y == 0)).sum())
    fp = int(((predicted == 1) & (y == 0)).sum())
    fn = int(((predicted == 0) & (y == 1)).sum())

    def divide(numerator: float, denominator: float) -> float:
        return float(numerator / denominator) if denominator else float("nan")

    return {
        "n": int(len(y)),
        "prevalence": float(y.mean()),
        "roc_auc": roc_auc(y, probability),
        "average_precision": average_precision(y, probability),
        "brier_score": float(np.mean((probability - y) ** 2)),
        "sensitivity": divide(tp, tp + fn),
        "specificity": divide(tn, tn + fp),
        "positive_predictive_value": divide(tp, tp + fp),
        "negative_predictive_value": divide(tn, tn + fn),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
    }


def bootstrap_intervals(
    y: np.ndarray,
    probability: np.ndarray,
    threshold: float,
    seed: int,
    iterations: int = 400,
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {"roc_auc": [], "brier_score": [], "sensitivity": [], "specificity": []}
    for _ in range(iterations):
        indices = rng.integers(0, len(y), len(y))
        sample_y = y[indices]
        if len(np.unique(sample_y)) < 2:
            continue
        metrics = classification_metrics(sample_y, probability[indices], threshold)
        for name in values:
            value = float(metrics[name])
            if math.isfinite(value):
                values[name].append(value)
    return {
        name: [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]
        for name, samples in values.items()
        if samples
    }


def subgroup_metrics(
    y: np.ndarray,
    probability: np.ndarray,
    threshold: float,
    group_values: np.ndarray,
) -> dict[str, dict[str, float | int]]:
    output: dict[str, dict[str, float | int]] = {}
    for value in sorted(np.unique(group_values)):
        mask = group_values == value
        if mask.sum() < 30 or len(np.unique(y[mask])) < 2:
            output[str(value)] = {"n": int(mask.sum()), "status": "too_small_or_single_class"}
        else:
            output[str(value)] = classification_metrics(y[mask], probability[mask], threshold)
    return output


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def train_and_evaluate(
    data_path: Path,
    artifact_path: Path,
    evaluation_path: Path,
    *,
    mode: str,
    model_version: str,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    dataset = load_feature_csv(data_path)
    train_mask, calibration_mask, evaluation_mask = group_split(dataset.participant_ids, seed)
    for name, mask in [("development", train_mask), ("calibration", calibration_mask), ("evaluation", evaluation_mask)]:
        if len(np.unique(dataset.labels[mask])) < 2:
            raise ValueError(f"{name} split contains only one outcome class")

    medians, means, scales = fit_preprocessor(dataset.features[train_mask])
    x_train = transform(dataset.features[train_mask], medians, means, scales)
    x_calibration = transform(dataset.features[calibration_mask], medians, means, scales)
    x_evaluation = transform(dataset.features[evaluation_mask], medians, means, scales)
    intercept, coefficients = fit_logistic(x_train, dataset.labels[train_mask], l2=2.0)

    calibration_logits = intercept + x_calibration @ coefficients
    calibration_intercept, calibration_coef_array = fit_logistic(
        calibration_logits[:, None], dataset.labels[calibration_mask], l2=1e-6
    )
    calibration_coefficient = float(calibration_coef_array[0])
    if calibration_coefficient <= 0:
        raise RuntimeError("calibration slope must be positive")
    calibration_probability = sigmoid(
        calibration_intercept + calibration_coefficient * calibration_logits
    )
    threshold = choose_threshold(dataset.labels[calibration_mask], calibration_probability, 0.80)

    evaluation_logits = intercept + x_evaluation @ coefficients
    evaluation_probability = sigmoid(
        calibration_intercept + calibration_coefficient * evaluation_logits
    )
    metrics = classification_metrics(dataset.labels[evaluation_mask], evaluation_probability, threshold)
    intervals = bootstrap_intervals(
        dataset.labels[evaluation_mask], evaluation_probability, threshold, seed + 1
    )
    eval_calibration_intercept, eval_calibration_slope_array = fit_logistic(
        evaluation_logits[:, None], dataset.labels[evaluation_mask], l2=1e-6
    )

    evaluation: dict[str, Any] = {
        "model_version": model_version,
        "mode": mode,
        "clinical_use_allowed": False,
        "dataset": {
            "path": data_path.name,
            "sha256": _sha256(data_path),
            "rows": int(len(dataset.labels)),
            "participants": int(len(np.unique(dataset.participant_ids))),
            "synthetic": mode == "demonstration",
        },
        "split": {
            "strategy": "participant-level 70/15/15",
            "development_rows": int(train_mask.sum()),
            "calibration_rows": int(calibration_mask.sum()),
            "evaluation_rows": int(evaluation_mask.sum()),
            "participant_overlap": 0,
            "seed": seed,
        },
        "operating_point": {
            "selection_set": "calibration",
            "target_sensitivity": 0.80,
            "threshold": threshold,
        },
        "evaluation_metrics": metrics,
        "bootstrap_95_percent_ci": intervals,
        "calibration_diagnostic": {
            "intercept_on_evaluation": float(eval_calibration_intercept),
            "slope_on_evaluation": float(eval_calibration_slope_array[0]),
            "note": "diagnostic only; do not refit on the evaluation split",
        },
        "subgroups": {
            "sex": subgroup_metrics(
                dataset.labels[evaluation_mask],
                evaluation_probability,
                threshold,
                dataset.sex[evaluation_mask],
            ),
            "age_band": subgroup_metrics(
                dataset.labels[evaluation_mask],
                evaluation_probability,
                threshold,
                dataset.age_band[evaluation_mask],
            ),
        },
        "limitations": [
            "Demonstration results use synthetic data and do not estimate clinical performance.",
            "Confidence intervals quantify resampling variation only, not dataset or transport uncertainty.",
            "Subgroup results are descriptive and require prespecified fairness criteria on real data.",
        ],
    }

    artifact: dict[str, Any] = {
        "schema_version": 1,
        "model_version": model_version,
        "mode": mode,
        "clinical_use_allowed": False,
        "intended_use": "Research-only screening risk estimate for adults aged 18-79 after a 14-day observation window.",
        "feature_names": FEATURE_NAMES,
        "preprocessing": {
            "imputer_median": medians.tolist(),
            "mean": means.tolist(),
            "scale": scales.tolist(),
        },
        "model": {
            "type": "l2_logistic_regression",
            "intercept": intercept,
            "coefficients": coefficients.tolist(),
        },
        "calibration": {
            "type": "logistic_platt",
            "intercept": calibration_intercept,
            "coefficient": calibration_coefficient,
            "selection_split": "calibration",
        },
        "thresholds": {
            "screen_positive": threshold,
            "lower_risk_max": threshold * 0.5,
        },
        "training_metadata": evaluation["dataset"] | evaluation["split"],
        "evaluation_summary": {
            "roc_auc": metrics["roc_auc"],
            "brier_score": metrics["brier_score"],
            "sensitivity": metrics["sensitivity"],
            "specificity": metrics["specificity"],
        },
        "release_gates": {
            "external_validation_passed": False,
            "prospective_pilot_passed": False,
            "clinical_safety_review_passed": False,
            "privacy_security_review_passed": False,
        },
    }
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    evaluation_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8")
    evaluation_path.write_text(json.dumps(evaluation, indent=2, ensure_ascii=False), encoding="utf-8")
    return artifact, evaluation

