"""Train the pre-specified gated ordinal fusion candidate on real NHANES data.

Model selection and early stopping use only NHANES 2011-2012 development/
calibration data. NHANES 2013-2014 is touched only with the explicit unlock flag.
The artifact is experimental unless every baseline-comparison gate passes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from ritmagula.calibration import apply_temperature, conformal_quantile, fit_temperature  # noqa: E402
from ritmagula.deep_risk import GatedOrdinalFusion, ordinal_loss, ordinal_probabilities  # noqa: E402
from ritmagula.evaluation import (  # noqa: E402
    participant_bootstrap_ci,
    subgroup_sensitivity_audit,
    threshold_for_sensitivity,
    weighted_risk_metrics,
)


SEEDS = [17, 43, 89]
ACTIVITY = [f"activity_hour_{hour:02d}" for hour in range(24)]
NUTRITION = [
    "calories_mean",
    "carbohydrate_mean",
    "protein_mean",
    "fat_mean",
    "sugar_mean",
    "fiber_mean",
    "late_meal_ratio",
    "confirmed_meal_days",
]
STATIC = [
    "age_years",
    "sex_male",
    "bmi",
    "waist_circumference_cm",
    "waist_to_height_ratio",
    "family_history_diabetes",
    "hypertension",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def class_balanced_survey_weights(labels: np.ndarray, survey_weights: np.ndarray) -> np.ndarray:
    result = survey_weights.astype(np.float64).copy()
    total = float(result.sum())
    for label in np.unique(labels):
        members = labels == label
        result[members] *= total / (len(np.unique(labels)) * max(float(result[members].sum()), 1e-12))
    return (result / np.mean(result)).astype(np.float32)


def fit_scaler(frame: pd.DataFrame, columns: list[str], indices: np.ndarray) -> dict[str, list[float]]:
    values = frame.iloc[indices][columns].to_numpy(dtype=np.float64)
    center = np.asarray(
        [np.median(column[np.isfinite(column)]) if np.any(np.isfinite(column)) else 0.0 for column in values.T],
        dtype=np.float64,
    )
    filled = np.where(np.isfinite(values), values, center)
    scale = np.std(filled, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-6), scale, 1.0)
    return {"center": center.tolist(), "scale": scale.tolist()}


def transform(frame: pd.DataFrame, columns: list[str], scaler: dict[str, list[float]]) -> tuple[np.ndarray, np.ndarray]:
    raw = frame[columns].to_numpy(dtype=np.float32)
    mask = np.isfinite(raw).astype(np.float32)
    center = np.asarray(scaler["center"], dtype=np.float32)
    scale = np.asarray(scaler["scale"], dtype=np.float32)
    values = (np.where(np.isfinite(raw), raw, center) - center) / scale
    return values.astype(np.float32), mask


def tensors(frame: pd.DataFrame, scalers: dict[str, dict[str, list[float]]]):
    return (
        *transform(frame, ACTIVITY, scalers["activity"]),
        *transform(frame, NUTRITION, scalers["nutrition"]),
        *transform(frame, STATIC, scalers["static"]),
    )


def probability(model, inputs: tuple[np.ndarray, ...], indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import torch

    model.eval()
    with torch.inference_mode():
        arguments = [torch.from_numpy(values[indices]) for values in inputs]
        logits, gates = model(*arguments)
        return ordinal_probabilities(logits).cpu().numpy(), gates.cpu().numpy()


def train_seed(
    seed: int,
    inputs: tuple[np.ndarray, ...],
    labels: np.ndarray,
    sample_weights: np.ndarray,
    train_indices: np.ndarray,
    calibration_indices: np.ndarray,
    max_epochs: int,
):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = GatedOrdinalFusion(len(NUTRITION), len(STATIC), embedding=32)
    train_dataset = TensorDataset(
        *(torch.from_numpy(values[train_indices]) for values in inputs),
        torch.from_numpy(labels[train_indices]).long(),
        torch.from_numpy(sample_weights[train_indices]),
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_dataset, batch_size=128, shuffle=True, generator=generator, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-3)
    best_state = None
    best_loss = float("inf")
    best_epoch = 0
    patience = 15
    for epoch in range(max_epochs):
        model.train()
        for batch in loader:
            *modalities, batch_labels, batch_weights = batch
            optimizer.zero_grad(set_to_none=True)
            cumulative, _ = model(*modalities)
            loss = ordinal_loss(cumulative, batch_labels, batch_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        calibration_probability, _ = probability(model, inputs, calibration_indices)
        score = log_loss(
            labels[calibration_indices],
            calibration_probability,
            sample_weight=sample_weights[calibration_indices],
            labels=[0, 1, 2],
        )
        if score < best_loss - 1e-5:
            best_loss = float(score)
            best_epoch = epoch + 1
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        elif epoch + 1 - best_epoch >= patience:
            break
    if best_state is None:
        raise RuntimeError("deep risk training did not produce a checkpoint")
    model.load_state_dict(best_state)
    return model.eval(), {"seed": seed, "best_epoch": best_epoch, "calibration_log_loss": best_loss}


def export_onnx(model, path: Path, sample: tuple[np.ndarray, ...]) -> float:
    import onnxruntime as ort
    import torch
    from torch import nn

    class Wrapper(nn.Module):
        def __init__(self, candidate):
            super().__init__()
            self.candidate = candidate

        def forward(self, *values):
            cumulative, gates = self.candidate(*values)
            return ordinal_probabilities(cumulative), gates

    wrapper = Wrapper(model).eval()
    names = ["activity", "activity_mask", "nutrition", "nutrition_mask", "static", "static_mask"]
    example = tuple(torch.from_numpy(values[:1]) for values in sample)
    torch.onnx.export(
        wrapper,
        example,
        path,
        input_names=names,
        output_names=["probabilities", "gates"],
        dynamic_axes={name: {0: "batch"} for name in [*names, "probabilities", "gates"]},
        opset_version=18,
        dynamo=False,
    )
    with torch.inference_mode():
        expected = wrapper(*(torch.from_numpy(values[:32]) for values in sample))[0].numpy()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(
        ["probabilities"],
        {name: values[:32] for name, values in zip(names, sample, strict=True)},
    )[0]
    return float(np.max(np.abs(expected - actual)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=PROJECT / "data")
    parser.add_argument("--artifact-dir", type=Path, default=PROJECT / "artifacts" / "risk_deep")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--unlock-temporal-test", action="store_true")
    args = parser.parse_args()

    development = pd.read_csv(args.data_root / "processed" / "nhanes_g.csv")
    labels = development["label"].astype(int).to_numpy()
    survey = development["survey_weight"].to_numpy(dtype=np.float64)
    train_indices, calibration_indices = train_test_split(
        np.arange(len(development)),
        test_size=0.25,
        random_state=20260803,
        stratify=labels,
    )
    scalers = {
        "activity": fit_scaler(development, ACTIVITY, train_indices),
        "nutrition": fit_scaler(development, NUTRITION, train_indices),
        "static": fit_scaler(development, STATIC, train_indices),
    }
    development_inputs = tensors(development, scalers)
    balanced_weights = class_balanced_survey_weights(labels, survey)
    models, training_log = [], []
    for seed in SEEDS:
        model, log = train_seed(
            seed,
            development_inputs,
            labels,
            balanced_weights,
            train_indices,
            calibration_indices,
            args.epochs,
        )
        models.append(model)
        training_log.append(log)
        print(log, flush=True)

    raw_calibration = np.mean(
        [probability(model, development_inputs, calibration_indices)[0] for model in models],
        axis=0,
    )
    temperature = fit_temperature(raw_calibration, labels[calibration_indices])
    calibrated = apply_temperature(raw_calibration, temperature)
    conformal_q = conformal_quantile(calibrated, labels[calibration_indices], alpha=0.10)
    threshold, sensitivity, specificity = threshold_for_sensitivity(
        (labels[calibration_indices] > 0).astype(int),
        calibrated[:, 1:].sum(axis=1),
        survey[calibration_indices],
        target=0.85,
    )

    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    files, parity = [], []
    for seed, model in zip(SEEDS, models, strict=True):
        path = args.artifact_dir / f"gated_fusion_seed_{seed}.onnx"
        drift = export_onnx(model, path, tuple(values[calibration_indices] for values in development_inputs))
        if drift > 1e-5:
            raise RuntimeError(f"deep ONNX parity gate failed for seed {seed}: {drift}")
        parity.append(drift)
        files.append({"path": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)})

    source_manifest = json.loads((args.data_root / "processed" / "nhanes_g.manifest.json").read_text(encoding="utf-8"))
    manifest: dict[str, object] = {
        "schema_version": 2,
        "synthetic": False,
        "clinical_use_allowed": False,
        "commercial_use_allowed": False,
        "selected_model": "gated_ordinal_fusion_experimental",
        "model_versions": {"risk": "nhanes-gated-ordinal-fusion-2.1.0", "calibration": "temperature-conformal-2.1.0"},
        "dataset_manifests": source_manifest["source_manifests"],
        "features": {"activity": ACTIVITY, "nutrition": NUTRITION, "static": STATIC},
        "scalers": scalers,
        "files": {"ensemble": files},
        "training": {"seeds": SEEDS, "log": training_log, "calibration_only_selection": True},
        "calibration": {
            "temperature": temperature,
            "conformal_quantile_90": conformal_q,
            "operating_point": {"threshold": threshold, "sensitivity": sensitivity, "specificity": specificity},
        },
        "deployment": {"runtime": "onnxruntime-cpu", "max_abs_parity_drift": max(parity)},
        "split": {
            "development_cycle": "NHANES 2011-2012",
            "calibration_fraction": 0.25,
            "temporal_external_test": "NHANES 2013-2014",
            "test_unlocked": bool(args.unlock_temporal_test),
        },
        "promoted_for_research_api": False,
    }
    metrics: dict[str, object] = {
        "training": training_log,
        "calibration_log_loss": float(log_loss(labels[calibration_indices], calibrated, sample_weight=survey[calibration_indices], labels=[0, 1, 2])),
        "temporal_test_locked": not args.unlock_temporal_test,
    }
    if args.unlock_temporal_test:
        external = pd.read_csv(args.data_root / "processed" / "nhanes_h.csv")
        external_inputs = tensors(external, scalers)
        external_labels = external["label"].astype(int).to_numpy()
        external_weights = external["survey_weight"].to_numpy(dtype=np.float64)
        raw_external = np.mean(
            [probability(model, external_inputs, np.arange(len(external)))[0] for model in models],
            axis=0,
        )
        external_probability = apply_temperature(raw_external, temperature)
        external_metrics = weighted_risk_metrics(
            external_labels,
            external_probability,
            external_weights,
            threshold,
            conformal_q,
        )
        external_metrics["auroc_bootstrap_95"] = participant_bootstrap_ci(
            external_labels,
            external_probability[:, 1:].sum(axis=1),
            external_weights,
            replicates=1000,
        )
        external_metrics["sex_subgroup"] = subgroup_sensitivity_audit(
            external["RIAGENDR"].to_numpy(dtype=float),
            external_labels,
            external_probability,
            external_weights,
            threshold,
        )
        baseline = json.loads((PROJECT / "reports" / "risk_metrics.json").read_text(encoding="utf-8"))["temporal_external_test"]
        subgroup = external_metrics["sex_subgroup"]
        gates = {
            "auroc_dysglycemia_gte_0_75": external_metrics["auroc_dysglycemia"] >= 0.75,
            "sensitivity_gte_0_85": external_metrics["sensitivity"] >= 0.85,
            "specificity_gte_0_40": external_metrics["specificity"] >= 0.40,
            "ece_lte_0_05": external_metrics["ece_multiclass"] <= 0.05,
            "calibration_slope_0_8_to_1_2": 0.8 <= external_metrics["calibration_slope"] <= 1.2,
            "conformal_coverage_gte_0_90": external_metrics["conformal_coverage"] >= 0.90,
            "subgroup_gap_lte_0_10_if_assessable": (
                not subgroup["gate_assessable"] or subgroup["max_sensitivity_gap"] <= 0.10
            ),
            "auroc_improvement_gte_0_01": external_metrics["auroc_dysglycemia"] >= baseline["auroc_dysglycemia"] + 0.01,
            "brier_not_worse_by_0_01": external_metrics["brier_dysglycemia"] <= baseline["brier_dysglycemia"] + 0.01,
        }
        manifest["release_gates"] = gates
        manifest["promoted_for_research_api"] = bool(all(gates.values()))
        metrics["temporal_external_test"] = external_metrics
        metrics["baseline_comparison"] = {
            "baseline_auroc": baseline["auroc_dysglycemia"],
            "deep_auroc": external_metrics["auroc_dysglycemia"],
            "delta_auroc": external_metrics["auroc_dysglycemia"] - baseline["auroc_dysglycemia"],
            "baseline_brier": baseline["brier_dysglycemia"],
            "deep_brier": external_metrics["brier_dysglycemia"],
        }
        metrics["release_gates"] = gates
    else:
        manifest["release_gates"] = {"temporal_external_test": False}

    (args.artifact_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path = PROJECT / "reports" / "risk_deep_metrics.json"
    report_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"artifact": str(args.artifact_dir), "metrics": metrics}, indent=2), flush=True)


if __name__ == "__main__":
    main()
