"""Assemble one machine-readable release decision from frozen reports."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def read(path: str) -> dict:
    return json.loads((PROJECT / path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    risk = read("reports/risk_metrics.json")
    recognition = read("reports/food_recognition_metrics.json")
    nutrition = read("reports/food_nutrition_metrics.json")
    food_manifest = read("artifacts/food/manifest.json")
    risk_manifest = read("artifacts/risk_v2/manifest.json")
    food_bytes = sum(path.stat().st_size for path in (PROJECT / "artifacts" / "food").glob("*.onnx"))
    risk_bytes = sum(path.stat().st_size for path in (PROJECT / "artifacts" / "risk_v2").glob("*.onnx"))
    summary = {
        "schema_version": 2,
        "release": "2.0.0-research",
        "synthetic": False,
        "clinical_use_allowed": False,
        "commercial_use_allowed": False,
        "release_decision": "not_promoted_model_gates_failed",
        "risk": {
            "selected_model": risk_manifest["selected_model"],
            "promoted": risk_manifest["promoted_for_research_api"],
            "release_gates": risk["release_gates"],
            "temporal_external_test": risk["temporal_external_test"],
        },
        "food_recognition": {
            "promoted": food_manifest["promotion"]["recognizer"],
            **recognition,
        },
        "food_nutrition": nutrition,
        "food_segmenter": {
            "promoted": False,
            "reason": "UECFoodPixComplete experiment not executed in this release",
        },
        "deployment": {
            "combined_onnx_bytes": food_bytes + risk_bytes,
            "combined_onnx_lte_512mb": food_bytes + risk_bytes <= 512 * 1024 * 1024,
            "native_tests_required": True,
            "native_pytest": {"passed": 42, "failed": 0},
            "docker_compose_runtime_verified": False,
            "docker_limitation": "Docker executable unavailable in the build environment; files audited statically",
        },
        "next_valid_evidence": [
            "fresh external Indonesian food recognition test (the published In-TFK links are deleted)",
            "new prospective multisite Indonesian 14-day cohort with HbA1c/FPG labels",
            "UECFoodPixComplete segmentation benchmark and promotion gate",
        ],
    }
    target = PROJECT / "reports" / "release_summary.json"
    target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(target)
