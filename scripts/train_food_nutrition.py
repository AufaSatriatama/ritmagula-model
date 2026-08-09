"""Fine-tune a real-data nutrition ensemble on participant-split CGMacros.

Mass remains the frozen Nutrition5k checkpoint output because CGMacros does not
contain measured grams. Calories and macros are fitted exclusively to natural
CGMacros annotations; no pseudo-labels or synthetic samples are accepted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from ritmagula.food_models import CGMacrosNutritionRegressor, cgmacros_nutrition_loss  # noqa: E402
from ritmagula.provenance import load_natural_manifest, sha256_file  # noqa: E402

SEEDS = [17, 43, 89]
Z90 = 1.6448536269514722
CHECKPOINT_SHA256 = "a2e35b7e76516c36b3e69446aa0295180406b96a58b9f91eaf3270d135536a9b"


@dataclass(frozen=True)
class MealSample:
    participant_id: int
    image_path: Path
    calories: float
    carbohydrate: float
    protein: float
    fat: float

    @property
    def targets(self) -> tuple[float, float, float, float]:
        return self.calories, self.carbohydrate, self.protein, self.fat


def a1c_label(value: float) -> str:
    if value < 5.7:
        return "normal"
    if value < 6.5:
        return "prediabetes"
    return "diabetes_range"


def participant_split(bio: pd.DataFrame, seed: int = 20260803) -> dict[int, str]:
    required = {"subject", "A1c PDL (Lab)"}
    if not required.issubset(bio.columns):
        raise ValueError("CGMacros bio.csv lacks subject/A1c columns")
    rng = np.random.default_rng(seed)
    assignments: dict[int, str] = {}
    for label in ["normal", "prediabetes", "diabetes_range"]:
        participants = sorted(
            int(row.subject)
            for row in bio[["subject", "A1c PDL (Lab)"]].itertuples(index=False, name="Bio")
            if a1c_label(float(row[1])) == label
        )
        rng.shuffle(participants)
        if len(participants) < 9:
            raise ValueError(f"too few CGMacros participants in {label}")
        calibration = participants[:3]
        test = participants[3:6]
        development = participants[6:]
        for participant in development:
            assignments[participant] = "development"
        for participant in calibration:
            assignments[participant] = "calibration"
        for participant in test:
            assignments[participant] = "test"
    counts = {name: list(assignments.values()).count(name) for name in ["development", "calibration", "test"]}
    if counts != {"development": 27, "calibration": 9, "test": 9}:
        raise ValueError(f"CGMacros participant split is not 27/9/9: {counts}")
    return assignments


def load_samples(root: Path) -> tuple[list[MealSample], pd.DataFrame, dict[str, int]]:
    bio_candidates = list(root.rglob("bio.csv"))
    if len(bio_candidates) != 1:
        raise ValueError("expected exactly one CGMacros bio.csv")
    bio = pd.read_csv(bio_candidates[0])
    samples: list[MealSample] = []
    qa = {"rows_with_image": 0, "rows_missing_targets": 0, "rows_missing_image_file": 0, "rows_outlier_rejected": 0}
    for participant_dir in sorted(path for path in root.rglob("CGMacros-*") if path.is_dir()):
        try:
            participant_id = int(participant_dir.name.split("-")[-1])
        except ValueError:
            continue
        csv_path = participant_dir / f"{participant_dir.name}.csv"
        if not csv_path.is_file():
            continue
        frame = pd.read_csv(csv_path, low_memory=False)
        columns = ["Calories", "Carbs", "Protein", "Fat", "Image path"]
        if not set(columns).issubset(frame.columns):
            raise ValueError(f"missing nutrition columns: {csv_path}")
        for row in frame[columns].itertuples(index=False, name=None):
            values = dict(zip(columns, row, strict=True))
            if pd.isna(values["Image path"]):
                continue
            qa["rows_with_image"] += 1
            target_values = [values[name] for name in ["Calories", "Carbs", "Protein", "Fat"]]
            if any(pd.isna(value) for value in target_values):
                qa["rows_missing_targets"] += 1
                continue
            calories, carbs, protein, fat = map(float, target_values)
            if not (10 <= calories <= 3000 and 0 <= carbs <= 500 and 0 <= protein <= 300 and 0 <= fat <= 300):
                qa["rows_outlier_rejected"] += 1
                continue
            relative = str(values["Image path"]).replace("\\", "/")
            image_path = participant_dir / Path(relative)
            if not image_path.is_file():
                qa["rows_missing_image_file"] += 1
                continue
            samples.append(MealSample(participant_id, image_path, calories, carbs, protein, fat))
    if len(samples) < 500:
        raise ValueError(f"unexpectedly few labeled CGMacros food images: {len(samples)}")
    return samples, bio, qa


def image_transform(image: Image.Image):
    from torchvision import transforms as T

    return T.Compose([
        T.Resize(348),
        T.CenterCrop(320),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])(image.convert("RGB"))


class MealDataset:
    def __init__(self, samples: list[MealSample]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        import torch

        sample = self.samples[index]
        with Image.open(sample.image_path) as image:
            tensor = image_transform(image)
        return tensor, torch.tensor(sample.targets, dtype=torch.float32)


FEATURE_CACHE_VERSION = "nutriconsistnet-v2-softplus-residual-1"


def feature_signature(samples: list[MealSample], manifest_sha: str) -> str:
    digest = hashlib.sha256()
    digest.update(FEATURE_CACHE_VERSION.encode())
    digest.update(CHECKPOINT_SHA256.encode())
    digest.update(manifest_sha.encode())
    for sample in samples:
        digest.update(str(sample.image_path).encode("utf-8"))
        digest.update(str(sample.participant_id).encode())
        digest.update(np.asarray(sample.targets, dtype=np.float32).tobytes())
    return digest.hexdigest()


def encode_all(
    model,
    samples: list[MealSample],
    *,
    cache_path: Path,
    signature: str,
    workers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    import torch
    from torch.utils.data import DataLoader

    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cached:
            cached_signature = str(cached["signature"].item())
            if cached_signature == signature:
                arrays = tuple(cached[name] for name in ["latent", "mass", "pretrained", "targets"])
                if all(len(value) == len(samples) for value in arrays):
                    print(f"loaded verified feature cache: {cache_path}", flush=True)
                    return arrays
        print("feature cache fingerprint mismatch; rebuilding", flush=True)

    loader = DataLoader(
        MealDataset(samples),
        batch_size=32,
        shuffle=False,
        num_workers=workers,
        persistent_workers=workers > 0,
    )
    latent, mass, pretrained, targets = [], [], [], []
    model.eval()
    with torch.inference_mode():
        for batch_index, (images, batch_targets) in enumerate(loader, start=1):
            batch_latent, batch_mass = model.encode(images)
            latent.append(batch_latent.numpy())
            mass.append(batch_mass.numpy())
            pretrained.append(model.pretrained_nutrients(batch_latent, batch_mass).numpy())
            targets.append(batch_targets.numpy())
            if batch_index % 10 == 0:
                print(f"encoded {min(batch_index * 32, len(samples))}/{len(samples)} images", flush=True)
    arrays = tuple(np.concatenate(value) for value in [latent, mass, pretrained, targets])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        signature=np.asarray(signature),
        latent=arrays[0],
        mass=arrays[1],
        pretrained=arrays[2],
        targets=arrays[3],
    )
    print(f"wrote feature cache: {cache_path}", flush=True)
    return arrays


def assemble_output(head, latent, mass, pretrained, mass_log_variance):
    import torch

    prediction = head(latent)
    nutrient_means = torch.log1p(pretrained) + prediction[:, :4]
    means = torch.cat([torch.log1p(mass), nutrient_means], dim=1)
    log_variances = torch.cat([
        mass_log_variance.expand(len(latent), 1),
        torch.clamp(prediction[:, 4:], -8, 6),
    ], dim=1)
    return torch.cat([means, log_variances], dim=1)


def train_head(
    latent: np.ndarray,
    mass: np.ndarray,
    pretrained: np.ndarray,
    targets: np.ndarray,
    split: list[str],
    seed: int,
):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    development = np.asarray([value == "development" for value in split])
    calibration = np.asarray([value == "calibration" for value in split])
    x = torch.from_numpy(latent).float()
    m = torch.from_numpy(mass).float()
    p = torch.from_numpy(pretrained).float()
    y = torch.from_numpy(targets).float()
    head = torch.nn.Linear(512, 8)
    with torch.no_grad():
        head.weight.zero_()
        # Robust global domain correction is a safer initialization than
        # replacing the pretrained prediction with the CGMacros mean.
        ratio = torch.median(
            torch.log1p(y[development]) - torch.log1p(p[development]),
            dim=0,
        ).values
        head.bias[:4] = ratio
        initial_residual = torch.log1p(y[development]) - torch.log1p(p[development]) - ratio
        head.bias[4:] = torch.log(torch.var(initial_residual, dim=0).clamp(min=1e-3))
    optimizer = torch.optim.AdamW(head.parameters(), lr=5e-4, weight_decay=2e-2)
    loader = DataLoader(
        TensorDataset(x[development], m[development], p[development], y[development]),
        batch_size=64,
        shuffle=True,
    )
    mass_log_variance = torch.tensor([CGMacrosNutritionRegressor.MASS_LOG_VARIANCE])
    best_state = None
    best_score = math.inf
    patience = 0
    for epoch in range(250):
        head.train()
        for bx, bm, bp, by in loader:
            optimizer.zero_grad(set_to_none=True)
            output = assemble_output(head, bx, bm, bp, mass_log_variance)
            loss, _ = cgmacros_nutrition_loss(output, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
            optimizer.step()
        if (epoch + 1) % 5:
            continue
        head.eval()
        with torch.inference_mode():
            output = assemble_output(
                head, x[calibration], m[calibration], p[calibration], mass_log_variance
            )
            predicted = torch.expm1(output[:, 1:5]).clamp(min=0)
            normalized_mae = torch.mean(torch.abs(predicted - y[calibration]) / (y[calibration].mean(dim=0) + 1)).item()
        if normalized_mae < best_score - 1e-4:
            best_score = normalized_mae
            best_state = {name: value.detach().clone() for name, value in head.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if patience >= 8:
            break
    if best_state is None:
        raise RuntimeError("nutrition head training did not produce a state")
    head.load_state_dict(best_state)
    print(f"seed={seed} calibration_normalized_mae={best_score:.4f}", flush=True)
    return head


def ensemble_summary(outputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    stacked = np.stack(outputs)
    mu = stacked[:, :, :5]
    log_variance = np.clip(stacked[:, :, 5:], -10, 8)
    natural = np.maximum(np.expm1(mu), 0)
    aleatoric = np.exp(log_variance) * np.exp(2 * mu)
    return np.mean(natural, axis=0), np.mean(aleatoric, axis=0) + np.var(natural, axis=0)


def head_outputs(
    heads, latent: np.ndarray, mass: np.ndarray, pretrained: np.ndarray
) -> list[np.ndarray]:
    import torch

    x = torch.from_numpy(latent).float()
    m = torch.from_numpy(mass).float()
    p = torch.from_numpy(pretrained).float()
    mass_log_variance = torch.tensor([CGMacrosNutritionRegressor.MASS_LOG_VARIANCE])
    outputs = []
    for head in heads:
        head.eval()
        with torch.inference_mode():
            outputs.append(assemble_output(head, x, m, p, mass_log_variance).numpy())
    return outputs


def export_model(model, path: Path, sample: np.ndarray) -> float:
    import onnxruntime as ort
    import torch

    model.eval()
    tensor = torch.from_numpy(sample).float()
    torch.onnx.export(
        model,
        tensor[:1],
        path,
        input_names=["image"],
        output_names=["nutrition"],
        dynamic_axes={"image": {0: "batch"}, "nutrition": {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )
    with torch.inference_mode():
        expected = model(tensor).numpy()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(None, {session.get_inputs()[0].name: sample.astype(np.float32)})[0]
    drift = float(np.max(np.abs(expected - actual)))
    if drift > 1e-4:
        raise RuntimeError(f"nutrition ONNX parity failed: {drift}")
    return drift


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=PROJECT / "data")
    parser.add_argument("--artifact-dir", type=Path, default=PROJECT / "artifacts" / "food")
    parser.add_argument("--seeds", type=int, default=3, choices=[1, 3])
    parser.add_argument(
        "--feature-cache",
        type=Path,
        default=PROJECT / "data" / "processed" / "cgmacros_nutriconsistnet_features.npz",
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--unlock-test", action="store_true", help="required to evaluate the frozen 9-participant test")
    args = parser.parse_args()

    cg_manifest_path = args.data_root / "manifests" / "cgmacros.json"
    checkpoint_manifest_path = args.data_root / "manifests" / "nutrition5k_checkpoint.json"
    cg_manifest = load_natural_manifest(cg_manifest_path)
    checkpoint_manifest = json.loads(checkpoint_manifest_path.read_text(encoding="utf-8"))
    if checkpoint_manifest.get("synthetic") is not False:
        raise ValueError("synthetic checkpoint prohibited")
    checkpoint_path = Path(checkpoint_manifest["raw_path"])
    if sha256_file(checkpoint_path) != CHECKPOINT_SHA256:
        raise ValueError("Nutrition5k checkpoint checksum mismatch")

    samples, bio, qa = load_samples(Path(cg_manifest["extracted_path"]))
    assignments = participant_split(bio)
    split = [assignments[sample.participant_id] for sample in samples]
    split_summary = {
        name: {
            "participants": len({s.participant_id for s, value in zip(samples, split, strict=True) if value == name}),
            "images": split.count(name),
        }
        for name in ["development", "calibration", "test"]
    }
    print(json.dumps({"samples": len(samples), "split": split_summary, "qa": qa}, indent=2), flush=True)

    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    base_model = CGMacrosNutritionRegressor()
    compatibility = base_model.load_nutrition5k_checkpoint(checkpoint)
    signature = feature_signature(samples, str(cg_manifest["sha256"]))
    latent, mass, pretrained, targets = encode_all(
        base_model,
        samples,
        cache_path=args.feature_cache,
        signature=signature,
        workers=args.workers,
    )
    heads = [
        train_head(latent, mass, pretrained, targets, split, seed)
        for seed in SEEDS[: args.seeds]
    ]
    all_outputs = head_outputs(heads, latent, mass, pretrained)
    ensemble_mean, ensemble_variance = ensemble_summary(all_outputs)

    calibration = np.asarray([value == "calibration" for value in split])
    test = np.asarray([value == "test" for value in split])
    interval_scale = np.ones(5, dtype=float)
    for target_index in range(4):
        output_index = target_index + 1
        residual = np.abs(targets[calibration, target_index] - ensemble_mean[calibration, output_index])
        denominator = Z90 * np.sqrt(np.maximum(ensemble_variance[calibration, output_index], 1e-8))
        interval_scale[output_index] = float(np.clip(np.quantile(residual / denominator, 0.90), 0.25, 5.0))

    if not args.unlock_test:
        raise SystemExit(
            "configuration trained/calibrated; rerun with --unlock-test only after freeze to open the 9-participant test"
        )
    test_mean = ensemble_mean[test, 1:5]
    test_targets = targets[test]
    half_width = Z90 * np.sqrt(np.maximum(ensemble_variance[test, 1:5], 1e-8)) * interval_scale[1:5]
    coverage = np.mean((test_targets >= np.maximum(test_mean - half_width, 0)) & (test_targets <= test_mean + half_width), axis=0)
    error = test_mean - test_targets
    names = ["calories", "carbohydrate", "protein", "fat"]
    per_target = {
        name: {
            "mae": float(np.mean(np.abs(error[:, index]))),
            "mape": float(np.mean(np.abs(error[:, index]) / np.maximum(test_targets[:, index], 1))),
            "bias": float(np.mean(error[:, index])),
            "coverage_90": float(coverage[index]),
        }
        for index, name in enumerate(names)
    }
    calorie = per_target["calories"]
    atwater = 4 * test_mean[:, 1] + 4 * test_mean[:, 2] + 9 * test_mean[:, 3]
    metrics = {
        "n_test_images": int(test.sum()),
        "n_test_participants": split_summary["test"]["participants"],
        "per_target": per_target,
        "atwater_absolute_error_kcal": float(np.mean(np.abs(test_mean[:, 0] - atwater))),
        "mass": {
            "source": "frozen Nutrition5k checkpoint",
            "cgmacros_evaluation": "not possible; CGMacros has no measured mass grams",
            "reported_nutrition5k_mae_g": 26.2,
        },
    }
    gates = {
        "calorie_mae_lte_120": calorie["mae"] <= 120,
        "calorie_mape_lte_0_30": calorie["mape"] <= 0.30,
        "calorie_absolute_bias_lte_30": abs(calorie["bias"]) <= 30,
        "calorie_coverage_0_80_to_0_95": 0.80 <= calorie["coverage_90"] <= 0.95,
    }

    manifest_path = args.artifact_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("train/evaluate recognition first so the food artifact manifest exists")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    export_dataset = MealDataset([sample for sample, value in zip(samples, split, strict=True) if value == "test"])
    from torch.utils.data import DataLoader

    export_sample = next(iter(DataLoader(export_dataset, batch_size=4)))[0].numpy().astype(np.float32)
    descriptors = []
    parity = []
    for seed, head in zip(SEEDS[: args.seeds], heads, strict=True):
        model = CGMacrosNutritionRegressor()
        model.load_nutrition5k_checkpoint(checkpoint)
        model.cg_head.load_state_dict(head.state_dict())
        target = args.artifact_dir / f"nutrition_seed_{seed}.onnx"
        drift = export_model(model, target, export_sample)
        parity.append(drift)
        descriptors.append({"path": target.name, "sha256": sha256_file(target), "bytes": target.stat().st_size})
    total_food_bytes = sum(
        item.get("bytes", 0)
        for key, value in {**manifest.get("files", {}), "nutrition_ensemble": descriptors}.items()
        for item in (value if isinstance(value, list) else [value] if isinstance(value, dict) else [])
    )
    gates["combined_model_weights_lte_512mb"] = total_food_bytes <= 512 * 1024 * 1024
    promoted = all(gates.values())
    manifest["dataset_manifests"] = list(dict.fromkeys(manifest["dataset_manifests"] + [str(cg_manifest_path.resolve()), str(checkpoint_manifest_path.resolve())]))
    manifest["files"]["nutrition_ensemble"] = descriptors
    manifest["model_versions"]["nutrition"] = "nutrition5k-cgmacros-residual-2.1.0"
    manifest["calibration"]["nutrition_interval_scale"] = interval_scale.tolist()
    manifest["promotion"]["nutrition"] = promoted
    manifest.setdefault("evaluation", {})["nutrition"] = {
        "metrics": metrics,
        "release_gates": gates,
        "split": split_summary,
        "test_unlocked": True,
        "data_qa": qa,
    }
    manifest.setdefault("deployment", {})["nutrition"] = {
        "runtime": "onnxruntime-cpu",
        "fp32_max_abs_drift": max(parity),
        "quantization": "not selected; fp32 bundle remains below 512 MB gate",
        "combined_food_model_bytes": total_food_bytes,
    }
    manifest.setdefault("training", {})["nutrition"] = {
        "seeds": SEEDS[: args.seeds],
        "initialization": compatibility,
        "mass_branch": "frozen Nutrition5k; no CGMacros pseudo-label",
        "nutrient_branch": "frozen Nutrition5k mass-density prediction plus CGMacros log-residual",
        "feature_cache_signature": signature,
        "cgmacros_targets": names,
        "non_generative_augmentation_only": True,
    }
    manifest["warnings"] = list(dict.fromkeys(manifest.get("warnings", []) + [
        "Massa berasal dari checkpoint Nutrition5k dan tidak dapat divalidasi pada CGMacros karena gram makanan tidak tersedia.",
    ]))
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = {"metrics": metrics, "gates": gates, "promoted": promoted, "split": split_summary, "data_qa": qa}
    (PROJECT / "reports" / "food_nutrition_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.data_root / "processed" / "cgmacros_participant_split.json").write_text(
        json.dumps({str(key): value for key, value in sorted(assignments.items())}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"metrics": metrics, "gates": gates, "promoted": promoted}, indent=2), flush=True)


if __name__ == "__main__":
    main()
