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
    recognition_external = (
        read("reports/food_recognition_external_audit.json")
        if (PROJECT / "reports" / "food_recognition_external_audit.json").exists()
        else None
    )
    nutrition = read("reports/food_nutrition_metrics.json")
    nutrition_iterations = (
        read("reports/nutrition_iteration_summary.json")
        if (PROJECT / "reports" / "nutrition_iteration_summary.json").exists()
        else None
    )
    food_manifest = read("artifacts/food/manifest.json")
    risk_manifest = read("artifacts/risk_v2/manifest.json")
    deep_metrics = read("reports/risk_deep_metrics.json") if (PROJECT / "reports" / "risk_deep_metrics.json").exists() else None
    deep_manifest = read("artifacts/risk_deep/manifest.json") if (PROJECT / "artifacts" / "risk_deep" / "manifest.json").exists() else None
    segmentation = read("reports/food_segmentation_metrics.json") if (PROJECT / "reports" / "food_segmentation_metrics.json").exists() else None
    food_mvp = (
        read("reports/food_mvp_deployment.json")
        if (PROJECT / "reports" / "food_mvp_deployment.json").exists()
        else None
    )
    test_summary = read("reports/test_summary.json") if (PROJECT / "reports" / "test_summary.json").exists() else {"passed": None, "failed": None}
    food_bytes = sum(path.stat().st_size for path in (PROJECT / "artifacts" / "food").glob("*.onnx"))
    risk_bytes = sum(path.stat().st_size for path in (PROJECT / "artifacts" / "risk_v2").glob("*.onnx"))
    risk_passed = bool(risk["release_gates"]) and all(risk["release_gates"].values())
    food_component_promoted = any(
        bool(food_manifest["promotion"].get(component, False))
        for component in ("segmenter", "recognizer", "nutrition")
    )
    all_food_components_promoted = all(
        bool(food_manifest["promotion"].get(component, False))
        for component in ("segmenter", "recognizer", "nutrition")
    )
    food_mvp_ready = bool(
        food_manifest.get("mvp_assist", {}).get("enabled")
        and food_mvp
        and food_mvp.get("candidate_contract", {}).get("top3_every_run")
        and food_mvp.get("candidate_contract", {}).get(
            "image_nutrition_suppressed_every_run"
        )
        and food_mvp.get("confirmation_contract", {}).get("journal_ready")
        and food_mvp.get("latency_ms", {}).get("target_p95_lte_3000")
        and food_mvp.get("deployable_bundle", {}).get("target_lte_512_mib")
    )
    summary = {
        "schema_version": 2,
        "release": "2.1.0-research",
        "synthetic": False,
        "clinical_use_allowed": False,
        "commercial_use_allowed": False,
        "release_decision": (
            "all_components_promoted"
            if risk_passed and all_food_components_promoted
            else "risk_promoted_food_partial"
            if risk_passed and food_component_promoted
            else "risk_promoted_food_unavailable"
            if risk_passed
            else "not_promoted_model_gates_failed"
        ),
        "mvp_release_decision": (
            "risk_promoted_food_assist_ready"
            if risk_passed and food_mvp_ready
            else "food_assist_not_ready"
        ),
        "risk": {
            "selected_model": risk_manifest["selected_model"],
            "promoted": risk_manifest["promoted_for_research_api"],
            "release_gates": risk["release_gates"],
            "temporal_external_test": risk["temporal_external_test"],
        },
        "risk_deep_candidate": (
            {
                "selected_model": deep_manifest["selected_model"],
                "promoted": deep_manifest["promoted_for_research_api"],
                "release_gates": deep_metrics["release_gates"],
                "temporal_external_test": deep_metrics["temporal_external_test"],
                "historical_lightgbm_comparison": deep_metrics["baseline_comparison"],
                "comparison_to_current_selected_fallback": {
                    "selected_fallback_auroc": risk["temporal_external_test"]["auroc_dysglycemia"],
                    "selected_fallback_brier": risk["temporal_external_test"]["brier_dysglycemia"],
                    "deep_auroc": deep_metrics["temporal_external_test"]["auroc_dysglycemia"],
                    "deep_brier": deep_metrics["temporal_external_test"]["brier_dysglycemia"],
                    "delta_auroc": (
                        deep_metrics["temporal_external_test"]["auroc_dysglycemia"]
                        - risk["temporal_external_test"]["auroc_dysglycemia"]
                    ),
                    "brier_delta": (
                        deep_metrics["temporal_external_test"]["brier_dysglycemia"]
                        - risk["temporal_external_test"]["brier_dysglycemia"]
                    ),
                    "promotion_rule_passed": False,
                },
            }
            if deep_metrics and deep_manifest
            else {"status": "not_executed"}
        ),
        "food_recognition": {
            "promoted": food_manifest["promotion"]["recognizer"],
            "internal_test_valid_for_promotion": bool(
                food_manifest.get("evaluation", {}).get("test_score_valid_for_promotion", False)
            ),
            "external_domain_audit": recognition_external,
            **recognition,
        },
        "food_nutrition": {
            "frozen_test_baseline": nutrition,
            "calibration_only_iterations": nutrition_iterations,
        },
        "food_segmenter": {
            "promoted": food_manifest["promotion"]["segmenter"],
            "evaluation": segmentation or {"status": "not_executed"},
        },
        "food_mvp_assist": {
            "ready": food_mvp_ready,
            "strict_component_promotion_unchanged": not food_component_promoted,
            "requires_user_confirmation": True,
            "image_only_nutrition_serving": False,
            "deployment_audit": food_mvp or {"status": "not_executed"},
        },
        "mvp_controls": {
            "api_key_and_jwt": True,
            "production_auth_required": True,
            "constant_time_api_key_comparison": True,
            "in_process_rate_limit": True,
            "aggregate_pii_free_metrics": True,
            "request_body_limits": True,
            "security_and_privacy_headers": True,
            "compose_secret_file": True,
            "artifact_registry_and_rollback": True,
        },
        "deployment": {
            "combined_onnx_bytes": food_bytes + risk_bytes,
            "combined_onnx_lte_512mb": food_bytes + risk_bytes <= 512 * 1024 * 1024,
            "mvp_food_container_bundle_bytes": (
                food_mvp.get("deployable_bundle", {}).get("bytes") if food_mvp else None
            ),
            "mvp_food_container_bundle_lte_512mb": (
                food_mvp.get("deployable_bundle", {}).get("target_lte_512_mib")
                if food_mvp
                else None
            ),
            "native_tests_required": True,
            "native_pytest": test_summary,
            "docker_compose_runtime_verified": False,
            "docker_limitation": "Docker executable unavailable in the build environment; files audited statically",
        },
        "next_valid_evidence": [
            "independent smartphone/capture-session Indonesian recognition test; the public In-TFK transport contains only the professional subset",
            "new prospective multisite Indonesian 14-day cohort with HbA1c/FPG labels",
            "a segmentation candidate reaching calibration mIoU >=0.50 without test feedback, followed by the one-time locked UEC official test",
            "measured portion mass or multi-view/depth food data for identifiable nutrition estimation",
        ],
    }
    target = PROJECT / "reports" / "release_summary.json"
    target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(target)
