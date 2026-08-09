"""Train the audited stable-feature logistic fallback on real NHANES cycles."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from ritmagula.calibration import conformal_quantile  # noqa: E402
from ritmagula.evaluation import (  # noqa: E402
    participant_bootstrap_ci,
    subgroup_sensitivity_audit,
    threshold_for_sensitivity,
    weighted_risk_metrics,
)
from ritmagula.risk_features import RISK_FEATURE_NAMES  # noqa: E402
from ritmagula.stable_risk import TwoStageRiskLogistic  # noqa: E402


STABLE_FEATURES = [
    "age_years",
    "sex_male",
    "bmi",
    "waist_circumference_cm",
    "waist_to_height_ratio",
    "hypertension",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def fit_stage(frame: pd.DataFrame, labels: np.ndarray, weights: np.ndarray):
    pipeline = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(C=0.01, max_iter=2000, class_weight="balanced"),
    )
    pipeline.fit(
        frame[STABLE_FEATURES],
        labels,
        logisticregression__sample_weight=weights,
    )
    return pipeline


def logit(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(probability, 1e-7, 1 - 1e-7)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def fit_platt(raw_probability: np.ndarray, labels: np.ndarray, weights: np.ndarray):
    model = LogisticRegression(C=1e6, solver="lbfgs")
    model.fit(logit(raw_probability), labels, sample_weight=weights)
    return model


def calibrated_probability(dys_stage, conditional_stage, dys_platt, conditional_platt, frame):
    dys_raw = dys_stage.predict_proba(frame[STABLE_FEATURES])[:, 1]
    conditional_raw = conditional_stage.predict_proba(frame[STABLE_FEATURES])[:, 1]
    dys = dys_platt.predict_proba(logit(dys_raw))[:, 1]
    conditional = conditional_platt.predict_proba(logit(conditional_raw))[:, 1]
    return np.column_stack([1 - dys, dys * (1 - conditional), dys * conditional])


def stage_tensors(pipeline):
    import torch

    imputer: SimpleImputer = pipeline.named_steps["simpleimputer"]
    scaler: StandardScaler = pipeline.named_steps["standardscaler"]
    classifier: LogisticRegression = pipeline.named_steps["logisticregression"]
    indicator = getattr(imputer, "indicator_", None)
    indicator_indices = (
        np.asarray(indicator.features_, dtype=np.int64)
        if indicator is not None
        else np.empty(0, dtype=np.int64)
    )
    return {
        "median": torch.tensor(imputer.statistics_, dtype=torch.float32),
        "indicator_indices": torch.tensor(indicator_indices, dtype=torch.long),
        "center": torch.tensor(scaler.mean_, dtype=torch.float32),
        "scale": torch.tensor(scaler.scale_, dtype=torch.float32),
        "coefficient": torch.tensor(classifier.coef_[0], dtype=torch.float32),
        "intercept": torch.tensor(float(classifier.intercept_[0]), dtype=torch.float32),
    }


def build_module(dys_stage, conditional_stage, dys_platt, conditional_platt):
    import torch

    dys = stage_tensors(dys_stage)
    conditional = stage_tensors(conditional_stage)
    return TwoStageRiskLogistic(
        feature_indices=torch.tensor(
            [RISK_FEATURE_NAMES.index(name) for name in STABLE_FEATURES], dtype=torch.long
        ),
        dys_median=dys["median"],
        dys_indicator_indices=dys["indicator_indices"],
        dys_center=dys["center"],
        dys_scale=dys["scale"],
        dys_coefficient=dys["coefficient"],
        dys_intercept=dys["intercept"],
        conditional_median=conditional["median"],
        conditional_indicator_indices=conditional["indicator_indices"],
        conditional_center=conditional["center"],
        conditional_scale=conditional["scale"],
        conditional_coefficient=conditional["coefficient"],
        conditional_intercept=conditional["intercept"],
        dys_platt_slope=torch.tensor(float(dys_platt.coef_[0, 0]), dtype=torch.float32),
        dys_platt_intercept=torch.tensor(float(dys_platt.intercept_[0]), dtype=torch.float32),
        conditional_platt_slope=torch.tensor(
            float(conditional_platt.coef_[0, 0]), dtype=torch.float32
        ),
        conditional_platt_intercept=torch.tensor(
            float(conditional_platt.intercept_[0]), dtype=torch.float32
        ),
    ).eval()


def export_module(module, path: Path, parity_features: np.ndarray) -> float:
    import onnxruntime as ort
    import torch

    example = torch.from_numpy(parity_features[:1].astype(np.float32))
    torch.onnx.export(
        module,
        example,
        path,
        input_names=["features"],
        output_names=["probabilities"],
        dynamic_axes={"features": {0: "batch"}, "probabilities": {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )
    with torch.inference_mode():
        expected = module(torch.from_numpy(parity_features.astype(np.float32))).numpy()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(["probabilities"], {"features": parity_features.astype(np.float32)})[0]
    return float(np.max(np.abs(expected - actual)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=PROJECT / "data")
    parser.add_argument("--artifact-dir", type=Path, default=PROJECT / "artifacts" / "risk_stable")
    parser.add_argument(
        "--report-path", type=Path, default=PROJECT / "reports" / "risk_stable_metrics.json"
    )
    parser.add_argument("--unlock-temporal-test", action="store_true")
    args = parser.parse_args()

    development = pd.read_csv(args.data_root / "processed" / "nhanes_g.csv")
    labels = development["label"].to_numpy(dtype=int)
    weights = development["survey_weight"].to_numpy(dtype=float)
    train_indices, calibration_indices = train_test_split(
        np.arange(len(development)),
        test_size=0.25,
        random_state=20260803,
        stratify=labels,
    )
    dys_stage = fit_stage(
        development.iloc[train_indices],
        labels[train_indices] > 0,
        weights[train_indices],
    )
    positive_train = train_indices[labels[train_indices] > 0]
    conditional_stage = fit_stage(
        development.iloc[positive_train],
        labels[positive_train] > 1,
        weights[positive_train],
    )
    dys_cal_raw = dys_stage.predict_proba(
        development.iloc[calibration_indices][STABLE_FEATURES]
    )[:, 1]
    conditional_cal_raw = conditional_stage.predict_proba(
        development.iloc[calibration_indices][STABLE_FEATURES]
    )[:, 1]
    dys_platt = fit_platt(
        dys_cal_raw,
        labels[calibration_indices] > 0,
        weights[calibration_indices],
    )
    positive_calibration = labels[calibration_indices] > 0
    conditional_platt = fit_platt(
        conditional_cal_raw[positive_calibration],
        labels[calibration_indices][positive_calibration] > 1,
        weights[calibration_indices][positive_calibration],
    )
    calibration_probability = calibrated_probability(
        dys_stage,
        conditional_stage,
        dys_platt,
        conditional_platt,
        development.iloc[calibration_indices],
    )
    conformal_q = conformal_quantile(
        calibration_probability, labels[calibration_indices], alpha=0.10
    )
    threshold, calibration_sensitivity, calibration_specificity = threshold_for_sensitivity(
        labels[calibration_indices] > 0,
        calibration_probability[:, 1:].sum(axis=1),
        weights[calibration_indices],
        target=0.85,
    )

    module = build_module(dys_stage, conditional_stage, dys_platt, conditional_platt)
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = args.artifact_dir / "stable_two_stage_logistic.onnx"
    all_features = development[RISK_FEATURE_NAMES].to_numpy(dtype=np.float32)
    parity = export_module(module, artifact_path, all_features[calibration_indices[:64]])
    if parity > 1e-5:
        raise RuntimeError(f"stable logistic ONNX parity gate failed: {parity}")

    dys_stage_data = stage_tensors(dys_stage)
    raw_effect = (
        dys_stage_data["coefficient"].numpy()[: len(STABLE_FEATURES)]
        * float(dys_platt.coef_[0, 0])
        / dys_stage_data["scale"].numpy()[: len(STABLE_FEATURES)]
    )
    effect_norm = max(float(np.sum(np.abs(raw_effect))), 1e-12)
    effect = {name: 0.0 for name in RISK_FEATURE_NAMES}
    effect.update(
        {name: float(value / effect_norm) for name, value in zip(STABLE_FEATURES, raw_effect, strict=True)}
    )
    reference = {
        name: float(development.iloc[train_indices][name].median())
        if np.isfinite(development.iloc[train_indices][name].median())
        else 0.0
        for name in RISK_FEATURE_NAMES
    }
    source_manifest = json.loads(
        (args.data_root / "processed" / "nhanes_g.manifest.json").read_text(encoding="utf-8")
    )
    manifest = {
        "schema_version": 2,
        "synthetic": False,
        "clinical_use_allowed": False,
        "commercial_use_allowed": False,
        "model_versions": {
            "risk": "nhanes-stable-two-stage-logistic-2.1.0",
            "calibration": "weighted-platt-conformal-2.1.0",
        },
        "selected_model": "survey_weighted_two_stage_logistic_fallback",
        "feature_names": RISK_FEATURE_NAMES,
        "selected_stable_features": STABLE_FEATURES,
        "class_names": ["normal", "prediabetes", "diabetes_range"],
        "dataset_manifests": source_manifest["source_manifests"],
        "split": {
            "development_cycle": "NHANES 2011-2012",
            "calibration_fraction": 0.25,
            "temporal_external_test": "NHANES 2013-2014",
            "test_unlocked": bool(args.unlock_temporal_test),
            "temporal_test_reused_after_prior_failed_candidates": bool(args.unlock_temporal_test),
        },
        "files": {
            "ensemble": [
                {
                    "path": artifact_path.name,
                    "sha256": sha256(artifact_path),
                    "bytes": artifact_path.stat().st_size,
                }
            ]
        },
        "calibration": {
            "temperature": 1.0,
            "method": "survey-weighted Platt calibration embedded in ONNX",
            "conformal_quantile_90": conformal_q,
            "calibration_n": int(len(calibration_indices)),
        },
        "thresholds": {"elevated": max(threshold * 0.65, 0.05), "high": threshold},
        "calibration_operating_point": {
            "sensitivity": calibration_sensitivity,
            "specificity": calibration_specificity,
        },
        "explanation": {
            "method": "signed standardized dysglycemia logistic coefficients",
            "reference": reference,
            "linearized_effect": effect,
            "descriptions": {
                "age_years": "usia",
                "bmi": "indeks massa tubuh",
                "waist_circumference_cm": "lingkar pinggang",
                "waist_to_height_ratio": "rasio lingkar pinggang terhadap tinggi",
                "hypertension": "riwayat hipertensi",
            },
        },
        "deployment": {
            "runtime": "onnxruntime-cpu",
            "onnx_max_abs_drift": parity,
            "quantization": "not_required_small_linear_graph",
        },
        "limitations": [
            "Model sederhana dipilih karena fitur aktivitas berdimensi tinggi overfit pada calibration cycle.",
            "NHANES bukan validasi populasi Indonesia dan temporal test telah dipakai oleh kandidat sebelumnya.",
        ],
    }
    report: dict[str, object] = {
        "calibration_operating_point": manifest["calibration_operating_point"],
        "temporal_test_locked": not args.unlock_temporal_test,
    }
    if args.unlock_temporal_test:
        external = pd.read_csv(args.data_root / "processed" / "nhanes_h.csv")
        external_labels = external["label"].to_numpy(dtype=int)
        external_weights = external["survey_weight"].to_numpy(dtype=float)
        external_probability = calibrated_probability(
            dys_stage,
            conditional_stage,
            dys_platt,
            conditional_platt,
            external,
        )
        metrics = weighted_risk_metrics(
            external_labels,
            external_probability,
            external_weights,
            threshold,
            conformal_q,
        )
        metrics["auroc_bootstrap_95"] = participant_bootstrap_ci(
            external_labels,
            external_probability[:, 1:].sum(axis=1),
            external_weights,
            replicates=1000,
        )
        metrics["sex_subgroup"] = subgroup_sensitivity_audit(
            external["RIAGENDR"].to_numpy(dtype=float),
            external_labels,
            external_probability,
            external_weights,
            threshold,
        )
        gates = {
            "auroc_dysglycemia_gte_0_75": metrics["auroc_dysglycemia"] >= 0.75,
            "sensitivity_gte_0_85": metrics["sensitivity"] >= 0.85,
            "specificity_gte_0_40": metrics["specificity"] >= 0.40,
            "ece_lte_0_05": metrics["ece_multiclass"] <= 0.05,
            "calibration_slope_0_8_to_1_2": 0.8 <= metrics["calibration_slope"] <= 1.2,
            "conformal_coverage_gte_0_90": metrics["conformal_coverage"] >= 0.90,
        }
        subgroup = metrics["sex_subgroup"]
        gates["subgroup_gap_lte_0_10_if_assessable"] = (
            not subgroup["gate_assessable"] or subgroup["max_sensitivity_gap"] <= 0.10
        )
        manifest["release_gates"] = gates
        manifest["promoted_for_research_api"] = bool(all(gates.values()))
        report["temporal_external_test"] = metrics
        report["release_gates"] = gates
    else:
        manifest["release_gates"] = {"temporal_external_test": False}
        manifest["promoted_for_research_api"] = False
    (args.artifact_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"artifact": str(args.artifact_dir), "report": report}, indent=2), flush=True)


if __name__ == "__main__":
    main()
