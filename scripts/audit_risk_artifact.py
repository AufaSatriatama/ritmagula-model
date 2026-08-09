"""Reporting-only audit of the frozen risk artifact; never fits or tunes a model."""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from ritmagula.calibration import softmax  # noqa: E402
from ritmagula.risk_engine_v2 import RiskEngineV2  # noqa: E402
from ritmagula.schemas import RiskRequestV2  # noqa: E402


def weighted_net_benefit(y: np.ndarray, p: np.ndarray, w: np.ndarray, threshold: float) -> float:
    predicted = p >= threshold
    total = np.sum(w)
    tp = np.sum(w * (predicted & y)) / total
    fp = np.sum(w * (predicted & ~y)) / total
    return float(tp - fp * threshold / (1 - threshold))


def frozen_probability(engine: RiskEngineV2, vectors: np.ndarray) -> np.ndarray:
    seed_probability = []
    for session in engine.sessions:
        seed_probability.append(
            np.stack([session.predict_proba(row[None, :]) for row in vectors])
        )
    raw = np.mean(np.stack(seed_probability), axis=0)
    temperature = float(engine.manifest["calibration"]["temperature"])
    return softmax(np.log(np.clip(raw, 1e-12, 1)) / temperature, axis=1)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import psutil
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    engine = RiskEngineV2(PROJECT / "artifacts" / "risk_v2")
    test = pd.read_csv(PROJECT / "data" / "processed" / "nhanes_h.csv")
    names = engine.manifest["feature_names"]
    vectors = test[names].to_numpy(dtype=np.float32)
    calibrated = frozen_probability(engine, vectors)
    dysglycemia = calibrated[:, 1:].sum(axis=1)
    y = test["label"].to_numpy() > 0
    w = test["survey_weight"].to_numpy(dtype=float)
    thresholds = np.linspace(0.05, 0.60, 56)
    model_nb = np.asarray([weighted_net_benefit(y, dysglycemia, w, t) for t in thresholds])
    prevalence = float(np.average(y, weights=w))
    all_nb = prevalence - (1 - prevalence) * thresholds / (1 - thresholds)

    from sklearn.metrics import roc_auc_score

    reference = engine.manifest["explanation"]["reference"]
    groups = {
        "activity_removed": [
            name for name in names
            if name.startswith("activity_") or name in {"steps_mean", "valid_activity_days"}
        ],
        "nutrition_removed": [
            name for name in names
            if name in {
                "calories_mean", "carbohydrate_mean", "protein_mean", "fat_mean",
                "sugar_mean", "fiber_mean", "late_meal_ratio", "confirmed_meal_days",
                "nutrition_missing",
            }
        ],
        "profile_removed": [
            name for name in names
            if name in set(engine.manifest.get("selected_stable_features", []))
            or name in {
                "family_history_diabetes", "family_history_missing",
                "hypertension_missing",
            }
        ],
    }
    ablation = {
        "full_frozen_model": float(roc_auc_score(y, dysglycemia, sample_weight=w))
    }
    for label, removed in groups.items():
        altered = vectors.copy()
        for feature in removed:
            altered[:, names.index(feature)] = float(reference.get(feature, 0.0))
        ablated_probability = frozen_probability(engine, altered)[:, 1:].sum(axis=1)
        ablation[label] = float(roc_auc_score(y, ablated_probability, sample_weight=w))
    figure_dir = PROJECT / "reports" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(test["label"].to_numpy(dtype=int), np.argmax(calibrated, axis=1), labels=[0, 1, 2])
    plt.figure(figsize=(5.8, 4.8))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["normal", "prediabetes", "diabetes-range"],
        yticklabels=["normal", "prediabetes", "diabetes-range"],
    )
    plt.xlabel("Predicted argmax class")
    plt.ylabel("Observed HbA1c class")
    plt.title("Risk confusion matrix - temporal benchmark")
    plt.tight_layout()
    plt.savefig(figure_dir / "risk_confusion_matrix.png", dpi=180)
    plt.close()

    confidence = np.max(calibrated, axis=1)
    correct = np.argmax(calibrated, axis=1) == test["label"].to_numpy(dtype=int)
    observed, expected = [], []
    for lower, upper in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:], strict=True):
        members = (confidence > lower) & (confidence <= upper)
        if np.any(members):
            expected.append(float(np.average(confidence[members], weights=w[members])))
            observed.append(float(np.average(correct[members], weights=w[members])))
    plt.figure(figsize=(5.5, 4.5))
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.plot(expected, observed, marker="o", color="#0C7C86")
    plt.xlabel("Survey-weighted mean confidence")
    plt.ylabel("Survey-weighted observed accuracy")
    plt.title("Risk reliability - temporal benchmark")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(figure_dir / "risk_reliability.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7.2, 4.2))
    plt.plot(thresholds, model_nb, label="Frozen RitmaGula model", linewidth=2)
    plt.plot(thresholds, all_nb, label="Refer all", linestyle="--")
    plt.axhline(0, color="black", linewidth=1, label="Refer none")
    plt.xlabel("Dysglycemia referral threshold")
    plt.ylabel("Survey-weighted net benefit")
    plt.title("Decision curve - NHANES 2013-2014 temporal test")
    plt.legend(frameon=False)
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(figure_dir / "risk_decision_curve.png", dpi=180)
    plt.close()

    request = RiskRequestV2.model_validate_json(
        (PROJECT / "examples" / "risk_v2_complete.json").read_text(encoding="utf-8")
    )
    for _ in range(10):
        engine.predict(request)
    process = psutil.Process(os.getpid())
    rss_before = process.memory_info().rss
    timings = []
    for _ in range(200):
        started = time.perf_counter()
        engine.predict(request)
        timings.append((time.perf_counter() - started) * 1000)
    rss_after = process.memory_info().rss
    timings.sort()
    report = {
        "reporting_only_no_fitting": True,
        "artifact_version": engine.manifest["model_versions"]["risk"],
        "temporal_test": "NHANES 2013-2014",
        "decision_curve": {
            "thresholds": thresholds.tolist(),
            "model_net_benefit": model_nb.tolist(),
            "refer_all_net_benefit": all_nb.tolist(),
        },
        "inference_perturbation_ablation": {
            "method": "reporting-only replacement by development reference; no refitting or test-based selection",
            "auroc_dysglycemia": ablation,
        },
        "latency_ms": {
            "runs": len(timings),
            "median": statistics.median(timings),
            "p95": float(np.quantile(timings, 0.95)),
            "target_p95_lte_100": float(np.quantile(timings, 0.95)) <= 100,
        },
        "memory_rss_bytes": {
            "before": rss_before,
            "after": rss_after,
            "drift": rss_after - rss_before,
        },
    }
    (PROJECT / "reports" / "risk_deployment.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"latency_ms": report["latency_ms"], "figure": str(figure_dir / "risk_decision_curve.png")}, indent=2))
