"""Assemble the calibration-only natural nutrition experiments into one audit."""

from __future__ import annotations

import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT / "reports"
FOOD_MANIFEST = PROJECT / "artifacts" / "food" / "manifest.json"


def read(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def json_lines(name: str) -> list[dict]:
    output = []
    for line in (REPORTS / name).read_text(encoding="utf-8").splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and "calibration" in value:
            output.append(value)
    return output


def calorie(metrics: dict) -> dict:
    if "per_target" in metrics:
        return metrics["per_target"]["calories"]
    return {
        "mae": metrics["mae"][0],
        "mape": metrics["mape"][0],
        "bias": metrics["bias"][0],
    }


def main() -> None:
    dino_frozen = read("nutrition_dinov2_benchmark.json")
    dino_spatial = read("nutrition_dinov2_spatial_benchmark.json")
    dino_token = read("nutrition_dino_token_metrics.json")
    dino_finetune = read("nutrition_dino_finetune_metrics.json")
    iterations = [
        {
            "name": "dinov2_frozen_cls_extratrees",
            "calibration": dino_frozen["selection"]["calibration"],
            "test_locked": True,
        },
        {
            "name": "dinov2_spatial_pooling_extratrees",
            "calibration": dino_spatial["selection"]["calibration"],
            "test_locked": True,
        },
        {
            "name": "dinov2_spatial_token_head",
            "calibration": dino_token["selection"]["calibration"],
            "test_locked": dino_token["test_locked"],
        },
        {
            "name": "dinov2_last_blocks_finetuned",
            "calibration": dino_finetune["selection"]["calibration"],
            "test_locked": dino_finetune["test_locked"],
        },
    ]
    for name, log in [
        ("nutriconsistnet_last_stage_256", "nutrition_nutriconsist_finetune.stdout.log"),
        ("nutriconsistnet_last_stage_320", "nutrition_nutriconsist_finetune_320.stdout.log"),
    ]:
        history = json_lines(log)
        if history:
            best = min(history, key=lambda row: row["calibration"]["per_target"]["calories"]["mae"])
            iterations.append(
                {
                    "name": name,
                    "calibration": best["calibration"],
                    "epochs_observed": len(history),
                    "stopped_without_test": True,
                    "test_locked": True,
                }
            )
    selected = min(iterations, key=lambda row: calorie(row["calibration"])["mae"])
    selected_calorie = calorie(selected["calibration"])
    summary = {
        "synthetic": False,
        "selection_basis": "CGMacros calibration participants only; test was not reopened for these candidates",
        "iterations": iterations,
        "selected_experimental_candidate": selected,
        "calibration_proxy_gates": {
            "calorie_mae_lte_120": selected_calorie["mae"] <= 120,
            "calorie_mape_lte_0_30": selected_calorie["mape"] <= 0.30,
            "calorie_absolute_bias_lte_30": abs(selected_calorie["bias"]) <= 30,
        },
        "release_decision": "not_promoted_calibration_far_below_prespecified_gate",
        "test_locked_for_new_candidates": True,
        "limitations": [
            "CGMacros supplies meal totals but no measured food mass for each image.",
            "A single uncontrolled RGB image does not identify hidden ingredients or depth reliably.",
            "Nutrition remains an interval requiring user correction; it is excluded from risk inference until confirmed.",
        ],
    }
    target = REPORTS / "nutrition_iteration_summary.json"
    target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if FOOD_MANIFEST.is_file():
        manifest = json.loads(FOOD_MANIFEST.read_text(encoding="utf-8"))
        manifest.setdefault("evaluation", {})["nutrition_calibration_iterations"] = {
            "selected_experimental_candidate": selected,
            "calibration_proxy_gates": summary["calibration_proxy_gates"],
            "test_locked": True,
            "release_decision": summary["release_decision"],
        }
        manifest.setdefault("promotion", {})["nutrition"] = False
        FOOD_MANIFEST.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
