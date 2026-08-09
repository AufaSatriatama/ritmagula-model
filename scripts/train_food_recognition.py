"""Fine-tune EfficientNetV2-S on In-TFK with pHash-grouped splits and OOD abstention."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from ritmagula.calibration import expected_calibration_error, fit_temperature, softmax  # noqa: E402
from ritmagula.food_models import EfficientNetV2Recognizer  # noqa: E402
from ritmagula.intfk import PreparedInTFKSample as Sample, load_prepared_intfk  # noqa: E402
from ritmagula.provenance import load_natural_manifest  # noqa: E402
from ritmagula.splitting import (  # noqa: E402
    assert_no_group_leakage,
    group_near_duplicate_hashes,
    perceptual_hash,
    stratified_group_split,
)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
SEEDS = [17, 43, 89]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def infer_label(image_path: Path, dataset_root: Path) -> str:
    generic = {
        "images", "image", "train", "training", "test", "testing", "val",
        "validation", "dataset", "data", "professional", "smartphone",
    }
    for parent in image_path.parents:
        if parent == dataset_root.parent:
            break
        normalized = parent.name.strip().lower().replace(" ", "_")
        if normalized and normalized not in generic and not normalized.isdigit():
            return normalized
    raise ValueError(f"cannot infer class directory for {image_path}")


def scan_intfk(root: Path, domain: str) -> list[Sample]:
    samples = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            samples.append(Sample(path, infer_label(path, root), domain))
    if not samples:
        raise ValueError(f"no In-TFK images found under {root}")
    return samples


def build_splits(samples: list[Sample], smartphone_holdout: bool) -> tuple[list[str], dict[str, int]]:
    hashes = [perceptual_hash(sample.path) for sample in samples]
    groups = group_near_duplicate_hashes(hashes, max_distance=4)
    labels_by_group: dict[str, set[str]] = {}
    for sample, group in zip(samples, groups, strict=True):
        labels_by_group.setdefault(group, set()).add(sample.label)
    conflicted_groups = {
        group for group, labels in labels_by_group.items() if len(labels) > 1
    }
    usable_indices = [
        index for index, group in enumerate(groups) if group not in conflicted_groups
    ]
    if not usable_indices:
        raise ValueError("all samples belong to cross-label near-duplicate clusters")
    base = stratified_group_split(
        [samples[index].label for index in usable_indices],
        [groups[index] for index in usable_indices],
        calibration_fraction=0.15,
        test_fraction=0.15,
    )
    # Smartphone photographs form the domain-shift test. A pHash cluster is kept
    # wholly in test whenever it contains any smartphone sample.
    smartphone_groups = (
        {
            group
            for sample, group in zip(samples, groups, strict=True)
            if sample.domain == "smartphone" and group not in conflicted_groups
        }
        if smartphone_holdout
        else set()
    )
    split = ["excluded_label_conflict"] * len(samples)
    for index, assignment in zip(usable_indices, base, strict=True):
        split[index] = "test" if groups[index] in smartphone_groups else assignment
    assert_no_group_leakage(groups, split)
    qa = {
        "near_duplicate_groups": len(set(groups)),
        "cross_label_groups_excluded": len(conflicted_groups),
        "cross_label_samples_excluded": split.count("excluded_label_conflict"),
    }
    return split, qa


def transforms(train: bool, image_size: int):
    from torchvision import transforms as T

    if train:
        return T.Compose(
            [
                T.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
                T.RandomHorizontalFlip(),
                T.RandomRotation(10),
                T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
    return T.Compose(
        [
            T.Resize(round(image_size * 1.085)),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


class FoodDataset:
    def __init__(self, samples: list[Sample], class_to_index: dict[str, int], train: bool, image_size: int):
        self.samples = samples
        self.class_to_index = class_to_index
        self.transform = transforms(train, image_size)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        import torch

        sample = self.samples[index]
        with Image.open(sample.path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, torch.tensor(self.class_to_index[sample.label], dtype=torch.long)


def infer(model, loader, device: str) -> tuple[np.ndarray, np.ndarray]:
    import torch

    logits, labels = [], []
    model.eval()
    with torch.inference_mode():
        for images, targets in loader:
            logits.append(model(images.to(device)).cpu().numpy())
            labels.append(targets.numpy())
    return np.concatenate(logits), np.concatenate(labels)


def train_seed(
    samples: list[Sample],
    splits: list[str],
    classes: list[str],
    seed: int,
    epochs: int,
    image_size: int,
    max_development_per_class: int,
    unfreeze_epoch: int,
    batch_size: int,
    workers: int,
    checkpoint_dir: Path,
    resume: bool,
):
    import torch
    from torch.utils.data import DataLoader

    torch.manual_seed(seed)
    np.random.seed(seed)
    class_to_index = {label: index for index, label in enumerate(classes)}
    development = [sample for sample, split in zip(samples, splits, strict=True) if split == "development"]
    calibration = [sample for sample, split in zip(samples, splits, strict=True) if split == "calibration"]
    if max_development_per_class:
        rng = np.random.default_rng(seed)
        limited: list[Sample] = []
        for label in classes:
            candidates = [sample for sample in development if sample.label == label]
            chosen = rng.choice(
                len(candidates), size=min(len(candidates), max_development_per_class), replace=False
            )
            limited.extend(candidates[int(index)] for index in chosen)
        development = limited
    if len(calibration) < len(classes):
        raise ValueError("calibration split is too small after smartphone holdout")
    train_loader = DataLoader(
        FoodDataset(development, class_to_index, True, image_size),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        persistent_workers=workers > 0,
    )
    calibration_loader = DataLoader(
        FoodDataset(calibration, class_to_index, False, image_size),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        persistent_workers=workers > 0,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = EfficientNetV2Recognizer(len(classes), pretrained=True).to(device)
    model.freeze_backbone()
    class_counts = np.bincount(
        [class_to_index[sample.label] for sample in development], minlength=len(classes)
    )
    loss_weights = np.sqrt(class_counts.sum() / np.maximum(class_counts, 1))
    loss_weights /= np.mean(loss_weights)
    loss_weights_tensor = torch.tensor(loss_weights, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.network.features.parameters(), "lr": 3e-5},
            {"params": model.network.classifier.parameters(), "lr": 2e-4},
        ],
        weight_decay=1e-3,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs * len(train_loader), 1), eta_min=3e-6
    )
    best_state = None
    best_f1 = -1.0
    patience = 0
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run_key = f"recognizer_{seed}_{image_size}_{len(development)}_{len(calibration)}"
    latest_path = checkpoint_dir / f"{run_key}_latest.pt"
    best_path = checkpoint_dir / f"{run_key}_best.pt"
    start_epoch = 0
    if resume and latest_path.is_file():
        saved = torch.load(latest_path, map_location="cpu", weights_only=False)
        expected = {
            "seed": seed,
            "image_size": image_size,
            "development_count": len(development),
            "calibration_count": len(calibration),
            "unfreeze_epoch": unfreeze_epoch,
        }
        if saved.get("configuration") != expected:
            raise ValueError(f"recognizer resume configuration mismatch: {latest_path}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        best_f1 = float(saved["best_f1"])
        start_epoch = int(saved["epoch"]) + 1
        patience = int(saved["patience"])
        if start_epoch >= unfreeze_epoch:
            model.unfreeze_last_stage()
        print(f"resumed recognizer seed={seed} at epoch={start_epoch + 1}", flush=True)
    for epoch in range(start_epoch, epochs):
        if epoch == unfreeze_epoch:
            model.unfreeze_last_stage()
        started = time.perf_counter()
        running_loss = 0.0
        model.train()
        for images, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            output = model(images.to(device))
            loss = torch.nn.functional.cross_entropy(
                output,
                targets.to(device),
                weight=loss_weights_tensor,
                label_smoothing=0.05,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.detach().cpu())
        logits, labels = infer(model, calibration_loader, device)
        score = f1_score(labels, np.argmax(logits, axis=1), average="macro")
        if score > best_f1 + 1e-4:
            best_f1 = float(score)
            torch.save(
                {name: value.detach().cpu() for name, value in model.state_dict().items()},
                best_path,
            )
            patience = 0
        else:
            patience += 1
        torch.save(
            {
                "epoch": epoch,
                "model": {name: value.detach().cpu() for name, value in model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_f1": best_f1,
                "patience": patience,
                "configuration": {
                    "seed": seed,
                    "image_size": image_size,
                    "development_count": len(development),
                    "calibration_count": len(calibration),
                    "unfreeze_epoch": unfreeze_epoch,
                },
            },
            latest_path,
        )
        print(
            f"seed={seed} epoch={epoch + 1}/{epochs} loss={running_loss / max(len(train_loader), 1):.4f} "
            f"seconds={time.perf_counter() - started:.1f} calibration_macro_f1={score:.4f}",
            flush=True,
        )
        if patience >= 3:
            break
    if best_path.is_file():
        best_state = torch.load(best_path, map_location="cpu", weights_only=True)
    if best_state is None:
        raise RuntimeError("recognition training did not produce a state")
    model.load_state_dict(best_state)
    return model.cpu(), best_f1


def export_and_quantize(model, path: Path, sample: np.ndarray) -> tuple[Path, dict[str, float | str]]:
    import torch
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model.eval()
    dummy = torch.from_numpy(sample[:1]).float()
    torch.onnx.export(
        model,
        dummy,
        path,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )
    with torch.inference_mode():
        expected = model(torch.from_numpy(sample).float()).numpy()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(None, {session.get_inputs()[0].name: sample.astype(np.float32)})[0]
    fp32_drift = float(np.max(np.abs(expected - actual)))
    if fp32_drift > 1e-4:
        raise RuntimeError(f"recognizer ONNX parity failed: {fp32_drift}")
    quantized = path.with_name(path.stem + ".int8.onnx")
    try:
        quantize_dynamic(str(path), str(quantized), weight_type=QuantType.QInt8)
        q_session = ort.InferenceSession(str(quantized), providers=["CPUExecutionProvider"])
        q_actual = q_session.run(None, {q_session.get_inputs()[0].name: sample.astype(np.float32)})[0]
        quantized_drift = float(np.max(np.abs(expected - q_actual)))
        if quantized_drift <= 0.02 and quantized.stat().st_size < path.stat().st_size:
            return quantized, {"fp32_max_abs_drift": fp32_drift, "int8_max_abs_drift": quantized_drift, "selected": "int8"}
        quantized.unlink(missing_ok=True)
    except Exception as exc:
        quantized.unlink(missing_ok=True)
        return path, {"fp32_max_abs_drift": fp32_drift, "selected": "fp32", "quantization_error": type(exc).__name__}
    return path, {"fp32_max_abs_drift": fp32_drift, "selected": "fp32", "int8_rejected": True}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=PROJECT / "data")
    parser.add_argument("--artifact-dir", type=Path, default=PROJECT / "artifacts" / "food")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=3, choices=[1, 3])
    parser.add_argument("--image-size", type=int, default=384, choices=[224, 256, 320, 384])
    parser.add_argument(
        "--max-development-per-class",
        type=int,
        default=0,
        help="Deterministic real-image cap for constrained hardware; zero uses all development images.",
    )
    parser.add_argument("--unfreeze-epoch", type=int, default=2, help="zero-based epoch to unfreeze the final EfficientNet stages")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--iteration-name", default="iteration_1_data_qa_baseline")
    parser.add_argument("--unlock-test", action="store_true", help="evaluate held-out images only after configuration freeze")
    args = parser.parse_args()
    professional_path = args.data_root / "manifests" / "intfk_professional.json"
    smartphone_path = args.data_root / "manifests" / "intfk_smartphone.json"
    prepared_splits: list[str] | None = None
    if professional_path.is_file():
        professional_manifest = load_natural_manifest(professional_path)
        if professional_manifest.get("index_path"):
            samples, prepared_splits, data_qa = load_prepared_intfk(professional_manifest)
            source_manifests = [str(professional_path.resolve())]
            smartphone_holdout = False
            dataset_name = "In-TFK professional (Kaggle transport v3; pHash-grouped)"
        elif smartphone_path.is_file():
            smartphone_manifest = load_natural_manifest(smartphone_path)
            samples = scan_intfk(Path(professional_manifest["extracted_path"]), "professional")
            samples += scan_intfk(Path(smartphone_manifest["extracted_path"]), "smartphone")
            source_manifests = [str(professional_path.resolve()), str(smartphone_path.resolve())]
            smartphone_holdout = True
            dataset_name = "In-TFK"
        else:
            raise ValueError("In-TFK professional manifest requires an audited index or smartphone manifest")
    else:
        fallback_path = args.data_root / "manifests" / "indonesian_food_mendeley.json"
        fallback_manifest = load_natural_manifest(fallback_path)
        samples = scan_intfk(Path(fallback_manifest["extracted_path"]), "web_search_reviewed")
        source_manifests = [str(fallback_path.resolve())]
        smartphone_holdout = False
        dataset_name = "Indonesian Food Image (explicit Mendeley fallback if prepared In-TFK is unavailable)"
    classes = sorted({sample.label for sample in samples})
    if not 8 <= len(classes) <= 40:
        raise ValueError(f"unexpected Indonesian food class count: {len(classes)}")
    if prepared_splits is None:
        splits, data_qa = build_splits(samples, smartphone_holdout)
    else:
        splits = prepared_splits
    split_counts = {
        name: splits.count(name)
        for name in ["development", "calibration", "test", "excluded_label_conflict"]
    }
    print(
        f"samples={len(samples)} classes={len(classes)} splits={split_counts} data_qa={data_qa}",
        flush=True,
    )
    trained = []
    for seed in SEEDS[: args.seeds]:
        trained.append(
            train_seed(
                samples,
                splits,
                classes,
                seed,
                args.epochs,
                args.image_size,
                args.max_development_per_class,
                args.unfreeze_epoch,
                args.batch_size,
                args.workers,
                args.artifact_dir / "experiments" / "checkpoints",
                args.resume,
            )
        )
    best_model, best_cal_f1 = max(trained, key=lambda item: item[1])

    import torch
    from torch.utils.data import DataLoader

    class_to_index = {label: index for index, label in enumerate(classes)}
    calibration_samples = [sample for sample, split in zip(samples, splits, strict=True) if split == "calibration"]
    test_samples = [sample for sample, split in zip(samples, splits, strict=True) if split == "test"]
    cal_loader = DataLoader(FoodDataset(calibration_samples, class_to_index, False, args.image_size), batch_size=16, shuffle=False)
    test_loader = DataLoader(FoodDataset(test_samples, class_to_index, False, args.image_size), batch_size=16, shuffle=False)
    cal_logits, cal_labels = infer(best_model, cal_loader, "cpu")
    temperature = fit_temperature(softmax(cal_logits, axis=1), cal_labels)
    if not args.unlock_test:
        reports = PROJECT / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        frozen = {
            "iteration_name": args.iteration_name,
            "calibration_macro_f1": best_cal_f1,
            "calibration_temperature": temperature,
            "configuration": {
                "epochs": args.epochs,
                "seeds": SEEDS[: args.seeds],
                "image_size": args.image_size,
                "max_development_per_class": args.max_development_per_class or None,
                "unfreeze_epoch_zero_based": args.unfreeze_epoch,
                "batch_size": args.batch_size,
            },
            "test_locked": True,
        }
        (reports / "food_recognition_frozen_candidate.json").write_text(
            json.dumps(frozen, indent=2) + "\n", encoding="utf-8"
        )
        raise SystemExit("candidate calibrated; rerun unchanged with --unlock-test to open the held-out test once")
    test_logits, test_labels = infer(best_model, test_loader, "cpu")
    test_probability = softmax(test_logits / temperature, axis=1)
    top3 = np.argsort(test_probability, axis=1)[:, -3:]
    metrics = {
        "n_test": len(test_labels),
        "macro_f1": float(f1_score(test_labels, np.argmax(test_probability, axis=1), average="macro")),
        "top1_accuracy": float(accuracy_score(test_labels, np.argmax(test_probability, axis=1))),
        "top3_accuracy": float(np.mean([label in row for label, row in zip(test_labels, top3, strict=True)])),
        "ece": float(expected_calibration_error(test_probability, test_labels)),
        "calibration_temperature": temperature,
    }
    gates = {
        "macro_f1_gte_0_75": metrics["macro_f1"] >= 0.75,
        "top3_accuracy_gte_0_90": metrics["top3_accuracy"] >= 0.90,
        "ece_lte_0_08": metrics["ece"] <= 0.08,
        "independent_capture_or_domain_shift_test": bool(
            smartphone_holdout
            or data_qa.get("independent_capture_burst_test_available", False)
        ),
    }
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    export_input = next(iter(test_loader))[0][:4].numpy().astype(np.float32)
    selected_path, parity = export_and_quantize(best_model, args.artifact_dir / "recognizer.onnx", export_input)
    if selected_path.name != "recognizer.onnx":
        shutil.copy2(selected_path, args.artifact_dir / "recognizer.selected.onnx")
        selected_path = args.artifact_dir / "recognizer.selected.onnx"
    descriptor = {"path": selected_path.name, "sha256": sha256(selected_path), "bytes": selected_path.stat().st_size}
    manifest = {
        "schema_version": 2,
        "synthetic": False,
        "clinical_use_allowed": False,
        "commercial_use_allowed": False,
        "model_versions": {"recognizer": "indonesian-food-efficientnetv2s-2.0.0", "segmenter": "unavailable", "nutrition": "unavailable"},
        "dataset_manifests": source_manifests,
        "classes": classes,
        "files": {"segmenter": None, "recognizer": descriptor, "nutrition_ensemble": []},
        "preprocessing": {
            "recognizer": {
                "size": [args.image_size, args.image_size],
                "resize_shorter": round(args.image_size * 1.085),
                "center_crop": True,
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            },
            "segmenter": {"size": [512, 512], "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
            "nutrition": {"size": [320, 320], "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        },
        "calibration": {
            "recognition_temperature": temperature,
            "unknown_probability_threshold": float(np.quantile(np.max(softmax(cal_logits / temperature, axis=1), axis=1), 0.05)),
            "unknown_entropy_threshold": float(np.quantile(-np.sum(softmax(cal_logits / temperature, axis=1) * np.log(np.clip(softmax(cal_logits / temperature, axis=1), 1e-12, 1)), axis=1), 0.95)),
            "reference_plate_diameter_cm": 25.0,
            "nutrition_interval_scale": [1, 1, 1, 1, 1],
        },
        "promotion": {
            "recognizer": bool(all(gates.values())),
            "segmenter": False,
            "nutrition": False,
            "research_api_fallback": (
                "recognizer_only_partial_response"
                if all(gates.values())
                else "service_not_ready_no_promoted_food_component"
            ),
        },
        "evaluation": {
            "metrics": metrics,
            "release_gates": gates,
            "dataset": dataset_name,
            "domain_shift_test": "In-TFK smartphone" if smartphone_holdout else "not available; pHash-grouped held-out test",
            "limitation": (
                "The pHash-held-out professional score is not an independent deployment estimate: "
                "64 of 66 sequential multi-angle capture-burst proxies cross the reconstructed splits. "
                "The paper's 1,020-image smartphone subset is not present in the public transport archive."
                if data_qa.get("independent_capture_burst_test_available") is False
                else ""
            ),
            "test_score_valid_for_promotion": bool(
                smartphone_holdout
                or data_qa.get("independent_capture_burst_test_available", False)
            ),
        },
        "deployment": {"runtime": "onnxruntime-cpu", "parity": parity},
        "training": {
            "epochs_requested": args.epochs,
            "seeds_trained": SEEDS[: args.seeds],
            "image_size": args.image_size,
            "max_development_per_class": args.max_development_per_class or None,
            "unfreeze_epoch_zero_based": args.unfreeze_epoch,
            "batch_size": args.batch_size,
            "workers": args.workers,
            "class_weighting": "inverse-sqrt development class frequency",
            "non_generative_augmentation_only": True,
        },
        "data_qa": data_qa,
    }
    reports = PROJECT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    iteration_path = reports / "food_recognition_iterations.json"
    iteration_log = json.loads(iteration_path.read_text(encoding="utf-8")) if iteration_path.is_file() else []
    iteration_log = [entry for entry in iteration_log if entry.get("name") != args.iteration_name]
    iteration_log.append({
        "name": args.iteration_name,
        "metrics": metrics,
        "gates": gates,
        "selection_rule": "calibration macro-F1 only; held-out test not used for checkpoint selection",
        "configuration": manifest["training"],
    })
    iteration_path.write_text(json.dumps(iteration_log, indent=2) + "\n", encoding="utf-8")
    manifest["iteration_log"] = iteration_log
    (args.artifact_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (reports / "food_recognition_metrics.json").write_text(json.dumps({"metrics": metrics, "gates": gates}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"metrics": metrics, "gates": gates, "artifact": str(selected_path)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
