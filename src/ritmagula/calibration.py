"""Calibration, uncertainty, and split-conformal helpers."""

from __future__ import annotations

import math

import numpy as np


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    values = values - np.max(values, axis=axis, keepdims=True)
    exponent = np.exp(values)
    return exponent / np.sum(exponent, axis=axis, keepdims=True)


def apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("probabilities must lie in [0, 1]")
    logits = np.log(np.clip(probabilities, 1e-12, 1.0))
    return softmax(logits / temperature)


def conformal_quantile(probabilities: np.ndarray, labels: np.ndarray, alpha: float = 0.10) -> float:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if probabilities.ndim != 2 or labels.shape != (probabilities.shape[0],):
        raise ValueError("probability/label shapes do not align")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    scores = 1.0 - probabilities[np.arange(len(labels)), labels]
    # Finite-sample higher quantile from split conformal prediction.
    rank = min(math.ceil((len(scores) + 1) * (1 - alpha)), len(scores))
    return float(np.partition(scores, rank - 1)[rank - 1])


def conformal_prediction_set(probabilities: np.ndarray, quantile: float) -> list[int]:
    values = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    selected = np.flatnonzero(1.0 - values <= quantile).tolist()
    return selected or [int(np.argmax(values))]


def expected_calibration_error(
    probabilities: np.ndarray,
    labels: np.ndarray,
    bins: int = 15,
) -> float:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    confidence = np.max(probabilities, axis=1)
    predicted = np.argmax(probabilities, axis=1)
    correct = predicted == labels
    error = 0.0
    boundaries = np.linspace(0, 1, bins + 1)
    for lower, upper in zip(boundaries[:-1], boundaries[1:], strict=True):
        members = (confidence > lower) & (confidence <= upper)
        if np.any(members):
            error += float(np.mean(members)) * abs(
                float(np.mean(correct[members])) - float(np.mean(confidence[members]))
            )
    return error


def fit_temperature(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """Fit one temperature without making SciPy a hard runtime dependency."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    grid = np.exp(np.linspace(math.log(0.25), math.log(5.0), 400))
    losses: list[float] = []
    for temperature in grid:
        calibrated = apply_temperature(probabilities, float(temperature))
        loss = -float(np.mean(np.log(np.clip(calibrated[np.arange(len(labels)), labels], 1e-12, 1))))
        losses.append(loss)
    return float(grid[int(np.argmin(losses))])
