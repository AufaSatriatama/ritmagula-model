"""Train/calibrate/freeze the survey-weighted NHANES LightGBM ensemble."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from ritmagula.calibration import (  # noqa: E402
    apply_temperature,
    conformal_quantile,
    fit_temperature,
)
from ritmagula.evaluation import (  # noqa: E402
    participant_bootstrap_ci,
    subgroup_sensitivity_audit,
    threshold_for_sensitivity,
    weighted_risk_metrics,
)
from ritmagula.risk_features import RISK_FEATURE_NAMES  # noqa: E402


SEEDS = [17, 43, 89]
ITERATIONS = [
    {"name": "iteration_1_data_qa_baseline", "num_leaves": 15, "min_child_samples": 30, "learning_rate": 0.04},
    {"name": "iteration_2_regularized", "num_leaves": 9, "min_child_samples": 50, "learning_rate": 0.03},
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def class_balanced_survey_weights(labels: np.ndarray, survey_weights: np.ndarray) -> np.ndarray:
    output = survey_weights.astype(float).copy()
    total = float(output.sum())
    for label in np.unique(labels):
        members = labels == label
        class_total = float(output[members].sum())
        output[members] *= total / (len(np.unique(labels)) * max(class_total, 1e-12))
    return output / np.mean(output)


def build_model(seed: int, config: dict[str, object]) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=500,
        learning_rate=float(config["learning_rate"]),
        num_leaves=int(config["num_leaves"]),
        min_child_samples=int(config["min_child_samples"]),
        max_depth=-1,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.25,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=4,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )


def export_onnx(model: lgb.LGBMClassifier, path: Path) -> None:
    from onnxmltools import convert_lightgbm
    from onnxmltools.convert.common.data_types import FloatTensorType

    converted = convert_lightgbm(
        model,
        initial_types=[("features", FloatTensorType([None, len(RISK_FEATURE_NAMES)]))],
        target_opset=15,
        zipmap=False,
    )
    path.write_bytes(converted.SerializeToString())


def onnx_parity(path: Path, features: np.ndarray, expected: np.ndarray) -> float:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    outputs = session.run(None, {session.get_inputs()[0].name: features.astype(np.float32)})
    candidate = None
    for output in reversed(outputs):
        array = np.asarray(output)
        if array.ndim == 2 and array.shape[1] == 3:
            candidate = array.astype(float)
            break
    if candidate is None:
        raise RuntimeError("converted ONNX model lacks probability tensor")
    return float(np.max(np.abs(candidate - expected)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=PROJECT / "data")
    parser.add_argument("--artifact-dir", type=Path, default=PROJECT / "artifacts" / "risk_v2")
    parser.add_argument(
        "--report-path",
        type=Path,
        default=PROJECT / "reports" / "risk_metrics.json",
        help="Explicit report target so locked experiments cannot overwrite the active release report.",
    )
    parser.add_argument("--unlock-temporal-test", action="store_true", help="evaluate 2013-2014 only after configuration freeze")
    args = parser.parse_args()
    development = pd.read_csv(args.data_root / "processed" / "nhanes_g.csv")
    X = development[RISK_FEATURE_NAMES]
    y = development["label"].astype(int).to_numpy()
    weights = development["survey_weight"].to_numpy(dtype=float)
    train_indices, calibration_indices = train_test_split(
        np.arange(len(development)),
        test_size=0.25,
        random_state=20260803,
        stratify=y,
    )
    selection: list[dict[str, object]] = []
    for config in ITERATIONS:
        models = []
        for seed in SEEDS:
            model = build_model(seed, config)
            model.fit(
                X.iloc[train_indices],
                y[train_indices],
                sample_weight=class_balanced_survey_weights(y[train_indices], weights[train_indices]),
            )
            models.append(model)
        probability = np.mean([model.predict_proba(X.iloc[calibration_indices]) for model in models], axis=0)
        binary = (y[calibration_indices] > 0).astype(int)
        selection.append(
            {
                "name": config["name"],
                "log_loss": float(log_loss(y[calibration_indices], probability, sample_weight=weights[calibration_indices], labels=[0, 1, 2])),
                "auroc_dysglycemia": float(
                    roc_auc_score(binary, probability[:, 1:].sum(axis=1), sample_weight=weights[calibration_indices])
                ),
                "models": models,
                "config": config,
            }
        )
    chosen = min(selection, key=lambda item: float(item["log_loss"]))
    models = chosen.pop("models")
    calibration_raw = np.mean(
        [model.predict_proba(X.iloc[calibration_indices]) for model in models],
        axis=0,
    )
    temperature = fit_temperature(calibration_raw, y[calibration_indices])
    calibration_probability = apply_temperature(calibration_raw, temperature)
    conformal_q = conformal_quantile(calibration_probability, y[calibration_indices], alpha=0.10)
    threshold, calibration_sensitivity, calibration_specificity = threshold_for_sensitivity(
        (y[calibration_indices] > 0).astype(int),
        calibration_probability[:, 1:].sum(axis=1),
        weights[calibration_indices],
        target=0.85,
    )

    artifact_dir = args.artifact_dir
    artifact_dir.mkdir(parents=True, exist_ok=True)
    files = []
    parity = []
    parity_features = X.iloc[calibration_indices[: min(64, len(calibration_indices))]].to_numpy(dtype=np.float32)
    for seed, model in zip(SEEDS, models, strict=True):
        path = artifact_dir / f"lightgbm_seed_{seed}.onnx"
        export_onnx(model, path)
        drift = onnx_parity(path, parity_features, model.predict_proba(parity_features))
        if drift > 1e-5:
            raise RuntimeError(f"ONNX parity gate failed for seed {seed}: {drift}")
        parity.append(drift)
        files.append({"path": path.name, "sha256": sha256(path), "bytes": path.stat().st_size})

    reference = X.iloc[train_indices].median(numeric_only=True).fillna(0)
    ensemble_importance = np.mean([model.feature_importances_ for model in models], axis=0)
    effect: dict[str, float] = {}
    for index, name in enumerate(RISK_FEATURE_NAMES):
        values = X.iloc[train_indices][name].to_numpy(dtype=float)
        finite = np.isfinite(values)
        if np.sum(finite) > 5 and np.nanstd(values) > 0:
            sign = np.sign(np.corrcoef(values[finite], (y[train_indices][finite] > 0).astype(float))[0, 1])
            if not np.isfinite(sign) or sign == 0:
                sign = 1
        else:
            sign = 1
        effect[name] = float(sign * ensemble_importance[index] / max(np.sum(ensemble_importance), 1))

    source_manifest = json.loads((args.data_root / "processed" / "nhanes_g.manifest.json").read_text(encoding="utf-8"))
    manifest: dict[str, object] = {
        "schema_version": 2,
        "synthetic": False,
        "clinical_use_allowed": False,
        "commercial_use_allowed": False,
        "model_versions": {"risk": "nhanes-lightgbm-ensemble-2.0.0", "calibration": "temperature-conformal-2.0.0"},
        "selected_model": "survey_weighted_lightgbm",
        "feature_names": RISK_FEATURE_NAMES,
        "class_names": ["normal", "prediabetes", "diabetes_range"],
        "dataset_manifests": source_manifest["source_manifests"],
        "split": {
            "development_cycle": "NHANES 2011-2012",
            "calibration_fraction": 0.25,
            "temporal_external_test": "NHANES 2013-2014",
            "test_unlocked": bool(args.unlock_temporal_test),
        },
        "iteration_log": [
            {key: value for key, value in item.items() if key not in {"models", "config"}}
            for item in selection
        ],
        "chosen_iteration": chosen["name"],
        "files": {"ensemble": files},
        "calibration": {
            "temperature": temperature,
            "conformal_quantile_90": conformal_q,
            "calibration_n": int(len(calibration_indices)),
        },
        "thresholds": {"elevated": max(threshold * 0.65, 0.05), "high": threshold},
        "calibration_operating_point": {
            "sensitivity": calibration_sensitivity,
            "specificity": calibration_specificity,
        },
        "explanation": {
            "method": "LightGBM gain importance signed by development association; offline report uses SHAP when installed",
            "reference": {name: float(reference[name]) for name in RISK_FEATURE_NAMES},
            "linearized_effect": effect,
            "descriptions": {
                "age_years": "usia",
                "bmi": "indeks massa tubuh",
                "waist_circumference_cm": "lingkar pinggang",
                "waist_to_height_ratio": "rasio lingkar pinggang terhadap tinggi",
                "activity_mean": "aktivitas per jam rata-rata",
                "calories_mean": "asupan energi harian terkonfirmasi",
                "carbohydrate_mean": "asupan karbohidrat harian terkonfirmasi",
            },
        },
        "deployment": {
            "runtime": "onnxruntime-cpu",
            "onnx_pytorch_or_lightgbm_max_abs_drift": max(parity),
            "quantization": "not_applied_tree_ensemble_already_below_size_gate",
        },
    }

    metrics: dict[str, object] = {
        "calibration_selection": [
            {key: value for key, value in item.items() if key not in {"config", "models"}}
            for item in selection
        ],
        "chosen_iteration": chosen["name"],
        "temporal_test_locked": not args.unlock_temporal_test,
    }
    if args.unlock_temporal_test:
        external = pd.read_csv(args.data_root / "processed" / "nhanes_h.csv")
        X_test = external[RISK_FEATURE_NAMES]
        y_test = external["label"].astype(int).to_numpy()
        w_test = external["survey_weight"].to_numpy(dtype=float)
        raw_test = np.mean([model.predict_proba(X_test) for model in models], axis=0)
        probability_test = apply_temperature(raw_test, temperature)
        external_metrics = weighted_risk_metrics(y_test, probability_test, w_test, threshold, conformal_q)
        external_metrics["auroc_bootstrap_95"] = participant_bootstrap_ci(
            y_test,
            probability_test[:, 1:].sum(axis=1),
            w_test,
            replicates=1000,
        )
        external_metrics["sex_subgroup"] = subgroup_sensitivity_audit(
            external["RIAGENDR"].to_numpy(dtype=float),
            y_test,
            probability_test,
            w_test,
            threshold,
        )
        gates = {
            "auroc_dysglycemia_gte_0_75": external_metrics["auroc_dysglycemia"] >= 0.75,
            "sensitivity_gte_0_85": external_metrics["sensitivity"] >= 0.85,
            "specificity_gte_0_40": external_metrics["specificity"] >= 0.40,
            "ece_lte_0_05": external_metrics["ece_multiclass"] <= 0.05,
            "calibration_slope_0_8_to_1_2": 0.8 <= external_metrics["calibration_slope"] <= 1.2,
            "conformal_coverage_gte_0_90": external_metrics["conformal_coverage"] >= 0.90,
        }
        subgroup = external_metrics["sex_subgroup"]
        gates["subgroup_gap_lte_0_10_if_assessable"] = (
            not subgroup["gate_assessable"] or subgroup["max_sensitivity_gap"] <= 0.10
        )
        manifest["release_gates"] = gates
        manifest["promoted_for_research_api"] = bool(all(gates.values()))
        metrics["temporal_external_test"] = external_metrics
        metrics["release_gates"] = gates

        figure_dir = PROJECT / "reports" / "figures"
        figure_dir.mkdir(parents=True, exist_ok=True)
        display = ConfusionMatrixDisplay(np.asarray(external_metrics["confusion_matrix"]), display_labels=["Normal", "Prediabetes", "Diabetes-range"])
        display.plot(cmap="Blues", colorbar=False)
        plt.tight_layout()
        plt.savefig(figure_dir / "risk_confusion_matrix.png", dpi=180)
        plt.close()
        bins = np.linspace(0, 1, 11)
        dys = probability_test[:, 1:].sum(axis=1)
        truth = (y_test > 0).astype(float)
        observed, predicted = [], []
        for lower, upper in zip(bins[:-1], bins[1:], strict=True):
            members = (dys > lower) & (dys <= upper)
            if np.any(members):
                observed.append(float(np.average(truth[members], weights=w_test[members])))
                predicted.append(float(np.average(dys[members], weights=w_test[members])))
        plt.plot([0, 1], [0, 1], "--", color="gray")
        plt.plot(predicted, observed, "o-")
        plt.xlabel("Predicted dysglycemia probability")
        plt.ylabel("Survey-weighted observed fraction")
        plt.tight_layout()
        plt.savefig(figure_dir / "risk_reliability.png", dpi=180)
        plt.close()
    else:
        manifest["release_gates"] = {"temporal_external_test": False}
        manifest["promoted_for_research_api"] = False

    (artifact_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"artifact": str(artifact_dir), "metrics": metrics}, indent=2), flush=True)


if __name__ == "__main__":
    main()
