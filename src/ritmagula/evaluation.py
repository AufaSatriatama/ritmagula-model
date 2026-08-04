"""Release-gate metrics with survey weights and participant bootstrap intervals."""

from __future__ import annotations

import math

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

from .calibration import expected_calibration_error


def threshold_for_sensitivity(
    labels_binary: np.ndarray,
    probabilities: np.ndarray,
    weights: np.ndarray,
    target: float = 0.85,
) -> tuple[float, float, float]:
    fpr, tpr, thresholds = roc_curve(labels_binary, probabilities, sample_weight=weights)
    eligible = np.flatnonzero(tpr >= target)
    if not len(eligible):
        index = int(np.argmax(tpr))
    else:
        index = int(eligible[np.argmin(fpr[eligible])])
    return float(thresholds[index]), float(tpr[index]), float(1 - fpr[index])


def calibration_slope(labels_binary: np.ndarray, probabilities: np.ndarray, weights: np.ndarray) -> float:
    logits = np.log(np.clip(probabilities, 1e-8, 1 - 1e-8) / np.clip(1 - probabilities, 1e-8, 1))
    model = LogisticRegression(C=1e6, solver="lbfgs")
    model.fit(logits.reshape(-1, 1), labels_binary, sample_weight=weights)
    return float(model.coef_[0, 0])


def weighted_risk_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    weights: np.ndarray,
    threshold: float,
    conformal_quantile: float,
) -> dict[str, object]:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    weights = np.asarray(weights, dtype=float)
    binary = (labels > 0).astype(int)
    dysglycemia = probabilities[:, 1:].sum(axis=1)
    predicted_binary = dysglycemia >= threshold
    tp = float(weights[(binary == 1) & predicted_binary].sum())
    fn = float(weights[(binary == 1) & ~predicted_binary].sum())
    tn = float(weights[(binary == 0) & ~predicted_binary].sum())
    fp = float(weights[(binary == 0) & predicted_binary].sum())
    prediction_sets = 1.0 - probabilities <= conformal_quantile
    covered = prediction_sets[np.arange(len(labels)), labels]
    return {
        "n": int(len(labels)),
        "class_counts": {str(key): int(value) for key, value in zip(*np.unique(labels, return_counts=True), strict=True)},
        "auroc_dysglycemia": float(roc_auc_score(binary, dysglycemia, sample_weight=weights)),
        "sensitivity": tp / max(tp + fn, 1e-12),
        "specificity": tn / max(tn + fp, 1e-12),
        "ece_multiclass": float(expected_calibration_error(probabilities, labels)),
        "calibration_slope": calibration_slope(binary, dysglycemia, weights),
        "brier_dysglycemia": float(brier_score_loss(binary, dysglycemia, sample_weight=weights)),
        "conformal_coverage": float(np.average(covered, weights=weights)),
        "mean_prediction_set_size": float(np.average(prediction_sets.sum(axis=1), weights=weights)),
        "confusion_matrix": confusion_matrix(labels, np.argmax(probabilities, axis=1), labels=[0, 1, 2]).tolist(),
    }


def participant_bootstrap_ci(
    labels: np.ndarray,
    dysglycemia: np.ndarray,
    weights: np.ndarray,
    *,
    replicates: int = 1000,
    seed: int = 20260803,
) -> dict[str, float | int]:
    rng = np.random.default_rng(seed)
    values: list[float] = []
    n = len(labels)
    binary = (np.asarray(labels) > 0).astype(int)
    for _ in range(replicates):
        indices = rng.integers(0, n, size=n)
        if np.unique(binary[indices]).size < 2:
            continue
        values.append(
            float(
                roc_auc_score(
                    binary[indices],
                    dysglycemia[indices],
                    sample_weight=weights[indices],
                )
            )
        )
    if not values:
        return {"replicates_valid": 0, "lower_95": math.nan, "upper_95": math.nan}
    return {
        "replicates_valid": len(values),
        "lower_95": float(np.quantile(values, 0.025)),
        "upper_95": float(np.quantile(values, 0.975)),
    }


def subgroup_sensitivity_audit(
    subgroup: np.ndarray,
    labels: np.ndarray,
    probabilities: np.ndarray,
    weights: np.ndarray,
    threshold: float,
    minimum_events: int = 100,
) -> dict[str, object]:
    binary = labels > 0
    predictions = probabilities[:, 1:].sum(axis=1) >= threshold
    results: dict[str, object] = {}
    sensitivities: list[float] = []
    for value in np.unique(subgroup[~np.isnan(subgroup)]):
        members = subgroup == value
        events = int(np.sum(binary[members]))
        if events < minimum_events:
            results[str(int(value))] = {"events": events, "assessed": False}
            continue
        event_members = members & binary
        sensitivity = float(np.average(predictions[event_members], weights=weights[event_members]))
        sensitivities.append(sensitivity)
        results[str(int(value))] = {"events": events, "assessed": True, "sensitivity": sensitivity}
    gap = max(sensitivities) - min(sensitivities) if len(sensitivities) >= 2 else None
    return {"groups": results, "max_sensitivity_gap": gap, "gate_assessable": gap is not None}
