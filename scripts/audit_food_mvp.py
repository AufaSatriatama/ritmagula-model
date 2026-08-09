"""Benchmark the real MVP-assist photo -> candidates -> confirmation path."""

from __future__ import annotations

import json
import statistics
import sys
import time
from datetime import time as meal_time
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from ritmagula.food_engine import FoodEngine  # noqa: E402
from ritmagula.food_quality import decode_and_assess  # noqa: E402
from ritmagula.schemas import FoodConfirmationRequest  # noqa: E402


def percentile(values: list[float], level: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), level))


def main() -> None:
    photos = sorted((PROJECT / "data" / "extracted" / "cgmacros").rglob("*.jpg"))[:8]
    if len(photos) < 4:
        raise RuntimeError("at least four natural CGMacros photos are required for the MVP audit")
    decoded = [decode_and_assess(path.read_bytes(), "image/jpeg") for path in photos]
    valid = [item for item in decoded if item.quality.passed]
    if len(valid) < 4:
        raise RuntimeError("fewer than four audit photos passed the quality gate")

    engine = FoodEngine(PROJECT / "artifacts" / "food", mode="mvp_assist")
    engine.analyze(valid[0], 25)
    durations: list[float] = []
    analyses = []
    for index in range(24):
        started = time.perf_counter()
        result = engine.analyze(valid[index % len(valid)], 25)
        durations.append((time.perf_counter() - started) * 1000)
        analyses.append(result)
        if len(result.candidates) != 3 or result.usage_mode != "mvp_assist":
            raise RuntimeError("MVP candidate generation contract failed")

    sample = analyses[0]
    confirmed = engine.confirm_mvp(
        FoodConfirmationRequest(
            analysis_request_id=sample.request_id,
            selected_label=sample.candidates[0].label,
            portion_preset="medium",
            modifiers={},
            meal_time=meal_time(12, 30),
            confirmed_by_user=True,
        )
    )
    descriptors = [
        PROJECT / "artifacts" / "food" / "recognizer.onnx",
        PROJECT / "artifacts" / "food" / "experiments" / "segformer_b0.onnx",
        PROJECT / "src" / "ritmagula" / "data" / "mvp_food_profiles.json",
    ]
    bundle_bytes = sum(path.stat().st_size for path in descriptors)
    payload = {
        "schema_version": 1,
        "synthetic": False,
        "clinical_use_allowed": False,
        "serving_mode": "mvp_assist",
        "natural_audit_dataset": "CGMacros photographs; images not copied into report",
        "sample_photos": len(valid),
        "runs": len(durations),
        "latency_ms": {
            "median": statistics.median(durations),
            "p95": percentile(durations, 95),
            "maximum": max(durations),
            "target_p95_lte_3000": percentile(durations, 95) <= 3000,
        },
        "deployable_bundle": {
            "bytes": bundle_bytes,
            "mebibytes": bundle_bytes / (1024**2),
            "target_lte_512_mib": bundle_bytes <= 512 * 1024 * 1024,
            "excluded_unpromoted_nutrition_ensemble_from_container": True,
        },
        "candidate_contract": {
            "top3_every_run": all(len(item.candidates) == 3 for item in analyses),
            "requires_confirmation_every_run": all(item.requires_user_confirmation for item in analyses),
            "image_nutrition_suppressed_every_run": all(item.nutrition is None for item in analyses),
        },
        "confirmation_contract": {
            "status": confirmed.status,
            "journal_ready": confirmed.journal_meal.provenance.confirmed_by_user,
            "interval_contains_estimate": (
                confirmed.nutrition.calories.lower_90
                <= confirmed.nutrition.calories.estimate
                <= confirmed.nutrition.calories.upper_90
            ),
            "profile_version": confirmed.basis.catalog_version,
        },
        "model_versions": engine.metadata["model_versions"],
        "limitations": [
            "Candidate recognition is experimental and failed the prior external domain gate.",
            "Nutrition uses exact or explicitly marked analog TKPI priors plus user-entered portion/modifiers.",
            "This is an engineering latency audit, not a food accuracy or clinical validation study.",
        ],
    }
    target = PROJECT / "reports" / "food_mvp_deployment.json"
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
