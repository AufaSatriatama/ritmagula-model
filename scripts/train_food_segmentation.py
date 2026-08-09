"""Compare SegFormer-B0 and DeepLabV3+-MobileNet on UECFoodPixComplete."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from ritmagula.food_models import (  # noqa: E402
    build_deeplabv3_mobilenet,
    build_segformer_b0,
    segmentation_logits,
    segmentation_training_loss,
)
from ritmagula.provenance import load_natural_manifest  # noqa: E402
from ritmagula.splitting import group_near_duplicate_hashes, perceptual_hash  # noqa: E402


CLASS_COUNT = 103  # background 0 plus labels 1..102


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def locate_split(root: Path, name: str) -> tuple[Path, Path]:
    candidates = [path for path in root.rglob(name) if path.is_dir()]
    for candidate in candidates:
        image_dir, mask_dir = candidate / "img", candidate / "mask"
        if image_dir.is_dir() and mask_dir.is_dir():
            return image_dir, mask_dir
    raise ValueError(f"cannot locate UECFoodPixComplete {name}/img and {name}/mask")


class SegmentationDataset:
    def __init__(self, pairs: list[tuple[Path, Path]], train: bool, size: int = 384):
        self.pairs = pairs
        self.train = train
        self.size = size

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        import torch
        from torchvision.transforms import functional as TF

        image_path, mask_path = self.pairs[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        with Image.open(mask_path) as source:
            mask = source.getchannel("R")
        image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        mask = mask.resize((self.size, self.size), Image.Resampling.NEAREST)
        if self.train and random.random() < 0.5:
            image, mask = TF.hflip(image), TF.hflip(mask)
        if self.train:
            angle = random.uniform(-8, 8)
            image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR)
            mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST)
            image = TF.adjust_brightness(image, random.uniform(0.85, 1.15))
            image = TF.adjust_contrast(image, random.uniform(0.85, 1.15))
        image_tensor = TF.normalize(TF.to_tensor(image), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        mask_tensor = torch.from_numpy(np.asarray(mask, dtype=np.uint8).copy()).long()
        return image_tensor, mask_tensor


def pairs(image_dir: Path, mask_dir: Path) -> list[tuple[Path, Path]]:
    output = []
    for image in sorted(image_dir.glob("*.jpg")):
        mask = mask_dir / f"{image.stem}.png"
        if mask.is_file():
            output.append((image, mask))
    return output


def grouped_development_calibration(items: list[tuple[Path, Path]]) -> tuple[list, list]:
    hashes = [perceptual_hash(image) for image, _ in items]
    groups = group_near_duplicate_hashes(hashes)
    unique = sorted(set(groups))
    random.Random(20260803).shuffle(unique)
    calibration_groups = set(unique[: max(1, round(len(unique) * 0.15))])
    development = [item for item, group in zip(items, groups, strict=True) if group not in calibration_groups]
    calibration = [item for item, group in zip(items, groups, strict=True) if group in calibration_groups]
    return development, calibration


def segmentation_metrics(confusion: np.ndarray) -> dict[str, float]:
    true_positive = np.diag(confusion)
    false_positive = confusion.sum(axis=0) - true_positive
    false_negative = confusion.sum(axis=1) - true_positive
    union = true_positive + false_positive + false_negative
    denominator = 2 * true_positive + false_positive + false_negative
    present = union > 0
    foreground = present.copy()
    foreground[0] = False
    iou = np.divide(true_positive, union, out=np.zeros_like(true_positive, dtype=float), where=union > 0)
    dice = np.divide(2 * true_positive, denominator, out=np.zeros_like(true_positive, dtype=float), where=denominator > 0)
    return {
        "miou": float(np.mean(iou[foreground])) if np.any(foreground) else 0.0,
        "macro_dice": float(np.mean(dice[foreground])) if np.any(foreground) else 0.0,
        "pixel_accuracy": float(true_positive.sum() / max(confusion.sum(), 1)),
    }


def evaluate(
    model,
    loader,
    device: str,
    *,
    horizontal_flip_tta: bool = False,
) -> dict[str, float]:
    import torch
    import torch.nn.functional as F

    confusion = np.zeros((CLASS_COUNT, CLASS_COUNT), dtype=np.int64)
    model.eval()
    with torch.inference_mode():
        for images, targets in loader:
            image_device = images.to(device)
            logits = segmentation_logits(model, image_device)
            if horizontal_flip_tta:
                flipped = segmentation_logits(model, torch.flip(image_device, dims=[3]))
                logits = (logits + torch.flip(flipped, dims=[3])) / 2
            logits = F.interpolate(logits, targets.shape[-2:], mode="bilinear", align_corners=False)
            predicted = torch.argmax(logits, dim=1).cpu().numpy().reshape(-1)
            truth = targets.numpy().reshape(-1)
            valid = (truth >= 0) & (truth < CLASS_COUNT)
            counts = np.bincount(CLASS_COUNT * truth[valid] + predicted[valid], minlength=CLASS_COUNT**2)
            confusion += counts.reshape(CLASS_COUNT, CLASS_COUNT)
    return segmentation_metrics(confusion)


def class_weights(items: list[tuple[Path, Path]]) -> np.ndarray:
    """Compute inverse-sqrt pixel weights from development masks only."""
    counts = np.zeros(CLASS_COUNT, dtype=np.int64)
    for _, mask_path in items:
        with Image.open(mask_path) as source:
            values = np.asarray(source.getchannel("R"), dtype=np.uint8)
        counts += np.bincount(values.reshape(-1), minlength=CLASS_COUNT)[:CLASS_COUNT]
    present = counts > 0
    frequencies = counts / max(counts.sum(), 1)
    weights = np.zeros(CLASS_COUNT, dtype=np.float64)
    weights[present] = 1 / np.sqrt(np.maximum(frequencies[present], 1e-12))
    weights[present] /= np.median(weights[present])
    weights = np.clip(weights, 0.20, 5.0)
    weights[0] = min(weights[0], 0.25)
    return weights.astype(np.float32)


def _set_segformer_encoder_trainable(model, trainable: bool) -> None:
    encoder = getattr(model, "segformer", None)
    if encoder is None:
        return
    for parameter in encoder.parameters():
        parameter.requires_grad = trainable


def train_candidate(
    name: str,
    development: list,
    calibration: list,
    *,
    epochs: int,
    size: int,
    batch_size: int,
    workers: int,
    warmup_epochs: int,
    checkpoint_dir: Path,
    weights: np.ndarray,
    resume: bool,
    restart_learning_rate: float | None,
):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    torch.manual_seed(17)
    random.seed(17)
    model = build_segformer_b0(CLASS_COUNT) if name == "segformer_b0" else build_deeplabv3_mobilenet(CLASS_COUNT)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    train_loader = DataLoader(
        SegmentationDataset(development, True, size),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        persistent_workers=workers > 0,
    )
    calibration_loader = DataLoader(
        SegmentationDataset(calibration, False, size),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        persistent_workers=workers > 0,
    )
    if name == "segformer_b0" and warmup_epochs:
        _set_segformer_encoder_trainable(model, False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)
    total_steps = max(len(train_loader) * epochs, 1)
    scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=total_steps, power=0.9)
    best_state, best_metrics = None, {"miou": -1.0}
    start_epoch = 0
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run_key = f"{name}_{size}_{len(development)}_{len(calibration)}"
    checkpoint_path = checkpoint_dir / f"{run_key}_latest.pt"
    best_path = checkpoint_dir / f"{run_key}_best.pt"
    if resume and checkpoint_path.is_file():
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        expected = {
            "name": name,
            "size": size,
            "development_count": len(development),
            "calibration_count": len(calibration),
            "loss_resolution": "native_logits",
        }
        legacy_expected = {key: value for key, value in expected.items() if key != "loss_resolution"}
        if saved.get("configuration") not in (expected, legacy_expected):
            raise ValueError(f"segmentation resume checkpoint configuration mismatch: {checkpoint_path}")
        if saved.get("configuration") == legacy_expected:
            print("migrating checkpoint from full-resolution to native-logit loss", flush=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start_epoch = int(saved["epoch"]) + 1
        best_metrics = saved["best_metrics"]
        if restart_learning_rate is not None and start_epoch < epochs:
            for group in optimizer.param_groups:
                group["lr"] = restart_learning_rate
                group["initial_lr"] = restart_learning_rate
            scheduler = torch.optim.lr_scheduler.PolynomialLR(
                optimizer,
                total_iters=max(len(train_loader) * (epochs - start_epoch), 1),
                power=0.9,
            )
            print(
                f"starting prespecified calibration-only learning-rate restart "
                f"at {restart_learning_rate:g} for epochs {start_epoch + 1}-{epochs}",
                flush=True,
            )
        elif (
            start_epoch < epochs
            and int(saved["scheduler"].get("total_iters", total_steps)) != total_steps
        ):
            raise ValueError(
                "epoch extension changes the scheduler; pass --restart-learning-rate "
                "to make the new calibration-only iteration explicit"
            )
        if name == "segformer_b0":
            _set_segformer_encoder_trainable(model, start_epoch >= warmup_epochs)
        print(f"resumed {name} at epoch {start_epoch + 1}", flush=True)
    weight_tensor = torch.from_numpy(weights).to(device)
    for epoch in range(start_epoch, epochs):
        if name == "segformer_b0" and epoch == warmup_epochs:
            _set_segformer_encoder_trainable(model, True)
        started = time.perf_counter()
        model.train()
        running_loss = 0.0
        for images, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = segmentation_logits(model, images.to(device))
            target_device = targets.to(device)
            loss, _ = segmentation_training_loss(logits, target_device, weight_tensor)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.detach().cpu())
        metrics = evaluate(model, calibration_loader, device)
        print(
            f"{name} epoch={epoch + 1}/{epochs} loss={running_loss / max(len(train_loader), 1):.4f} "
            f"seconds={time.perf_counter() - started:.1f} calibration={metrics}",
            flush=True,
        )
        if metrics["miou"] > best_metrics["miou"]:
            best_metrics = metrics
            torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, best_path)
        torch.save(
            {
                "epoch": epoch,
                "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_metrics": best_metrics,
                "configuration": {
                    "name": name,
                    "size": size,
                    "development_count": len(development),
                    "calibration_count": len(calibration),
                    "loss_resolution": "native_logits",
                },
            },
            checkpoint_path,
        )
    if best_path.is_file():
        best_state = torch.load(best_path, map_location="cpu", weights_only=True)
    if best_state is None:
        raise RuntimeError(f"{name} training did not produce a best checkpoint")
    model.load_state_dict(best_state)
    return model.cpu(), best_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=PROJECT / "data")
    parser.add_argument("--artifact-dir", type=Path, default=PROJECT / "artifacts" / "food")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--size", type=int, default=384, choices=[256, 384, 512])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--torch-threads", type=int, default=10)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument(
        "--restart-learning-rate",
        type=float,
        help="explicit LR restart for a calibration-only continuation after a completed checkpoint",
    )
    parser.add_argument(
        "--candidates",
        nargs="+",
        default=["segformer_b0", "deeplabv3_mobilenet"],
        choices=["segformer_b0", "deeplabv3_mobilenet"],
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--unlock-test", action="store_true")
    parser.add_argument("--horizontal-flip-tta", action="store_true")
    parser.add_argument("--max-development", type=int)
    parser.add_argument("--max-calibration", type=int)
    parser.add_argument("--max-test", type=int)
    args = parser.parse_args()
    if args.torch_threads < 1:
        parser.error("--torch-threads must be positive")
    import torch

    torch.set_num_threads(args.torch_threads)
    provenance_path = args.manifest
    if provenance_path is None:
        mirror = args.data_root / "manifests" / "uecfoodpixcomplete_hf.json"
        provenance_path = mirror if mirror.exists() else args.data_root / "manifests" / "uecfoodpixcomplete.json"
    manifest = load_natural_manifest(provenance_path)
    train_image, train_mask = locate_split(Path(manifest["extracted_path"]), "train")
    test_image, test_mask = locate_split(Path(manifest["extracted_path"]), "test")
    development, calibration = grouped_development_calibration(pairs(train_image, train_mask))
    test = pairs(test_image, test_mask)
    limiter = random.Random(20260808)
    limiter.shuffle(development)
    limiter.shuffle(calibration)
    limiter.shuffle(test)
    if args.max_development:
        development = development[: args.max_development]
    if args.max_calibration:
        calibration = calibration[: args.max_calibration]
    if args.max_test:
        test = test[: args.max_test]
    resource_limited = any(
        value is not None
        for value in [args.max_development, args.max_calibration, args.max_test]
    )
    weights = class_weights(development)
    candidates = {}
    for name in args.candidates:
        candidates[name] = train_candidate(
            name,
            development,
            calibration,
            epochs=args.epochs,
            size=args.size,
            batch_size=args.batch_size,
            workers=args.workers,
            warmup_epochs=args.warmup_epochs,
            checkpoint_dir=args.artifact_dir / "experiments" / "checkpoints",
            weights=weights,
            resume=args.resume,
            restart_learning_rate=args.restart_learning_rate,
        )
    selected_name, (selected_model, selected_calibration) = max(candidates.items(), key=lambda item: item[1][1]["miou"])

    from torch.utils.data import DataLoader
    import torch

    if args.horizontal_flip_tta:
        selected_calibration = evaluate(
            selected_model,
            DataLoader(
                SegmentationDataset(calibration, False, args.size),
                batch_size=args.batch_size,
                num_workers=args.workers,
            ),
            "cpu",
            horizontal_flip_tta=True,
        )
        candidates[selected_name] = (selected_model, selected_calibration)

    test_metrics = None
    if args.unlock_test:
        calibration_ready = (
            selected_calibration["miou"] >= 0.50
            and selected_calibration["macro_dice"] >= 0.60
        )
        if not calibration_ready:
            raise RuntimeError(
                "official test remains locked: frozen candidate has not met the "
                "prespecified calibration mIoU/Dice gates"
            )
        test_metrics = evaluate(
            selected_model,
            DataLoader(SegmentationDataset(test, False, args.size), batch_size=args.batch_size),
            "cpu",
            horizontal_flip_tta=args.horizontal_flip_tta,
        )
    gates = {
        "calibration_candidate_ready": bool(
            selected_calibration["miou"] >= 0.50
            and selected_calibration["macro_dice"] >= 0.60
        ),
        "miou_gte_0_50": bool(test_metrics and test_metrics["miou"] >= 0.50),
        "macro_dice_gte_0_60": bool(test_metrics and test_metrics["macro_dice"] >= 0.60),
        "full_dataset_evaluation": not resource_limited,
        "official_test_unlocked": bool(args.unlock_test),
    }
    experiment_dir = args.artifact_dir / "experiments"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    path = experiment_dir / f"{selected_name}.onnx"
    dummy = torch.zeros(1, 3, args.size, args.size)
    torch.onnx.export(
        selected_model,
        dummy,
        path,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )
    import onnxruntime as ort

    selected_model.eval()
    with torch.inference_mode():
        torch_logits = segmentation_logits(selected_model, dummy).numpy()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    onnx_logits = session.run(["logits"], {"image": dummy.numpy()})[0]
    parity_max_abs = float(np.max(np.abs(torch_logits - onnx_logits)))
    if parity_max_abs > 1e-4:
        raise RuntimeError(f"segmentation ONNX parity failed: max_abs={parity_max_abs}")
    food_manifest_path = args.artifact_dir / "manifest.json"
    food_manifest = json.loads(food_manifest_path.read_text(encoding="utf-8"))
    provenance_value = str(provenance_path.resolve())
    if provenance_value not in food_manifest["dataset_manifests"]:
        food_manifest["dataset_manifests"].append(provenance_value)
    food_manifest["segmentation_experiment"] = {
        "selected": selected_name,
        "candidate_calibration_metrics": {name: result[1] for name, result in candidates.items()},
        "test_metrics": test_metrics,
        "release_gates": gates,
        "resource_limited": resource_limited,
        "sample_counts": {
            "development": len(development),
            "calibration": len(calibration),
            "test": len(test) if args.unlock_test else 0,
        },
        "training": {
            "epochs": args.epochs,
            "input_size": args.size,
            "batch_size": args.batch_size,
            "workers": args.workers,
            "warmup_epochs": args.warmup_epochs,
            "restart_learning_rate": args.restart_learning_rate,
            "horizontal_flip_tta": args.horizontal_flip_tta,
            "class_weighting": "inverse-sqrt development pixels; background capped at 0.25",
            "loss_resolution": "native model logits; masks downsampled with nearest neighbour",
            "pretraining": (
                "nvidia/segformer-b0-finetuned-ade-512-512"
                if selected_name == "segformer_b0"
                else "torchvision COCO"
            ),
        },
        "test_reuse_prohibited": bool(args.unlock_test),
        "onnx_parity_max_abs": parity_max_abs,
        "artifact": {"path": str(path.relative_to(args.artifact_dir)), "sha256": sha256(path), "bytes": path.stat().st_size},
    }
    if all(gates.values()):
        promoted = args.artifact_dir / "segmenter.onnx"
        promoted.write_bytes(path.read_bytes())
        food_manifest["files"]["segmenter"] = {"path": promoted.name, "sha256": sha256(promoted), "bytes": promoted.stat().st_size}
        food_manifest["model_versions"]["segmenter"] = f"uec-{selected_name}-2.0.0"
        food_manifest["preprocessing"]["segmenter"]["size"] = [args.size, args.size]
        food_manifest["preprocessing"]["segmenter"]["horizontal_flip_tta"] = args.horizontal_flip_tta
        food_manifest["promotion"]["segmenter"] = True
    food_manifest_path.write_text(json.dumps(food_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    reports = PROJECT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "food_segmentation_metrics.json").write_text(
        json.dumps(food_manifest["segmentation_experiment"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(food_manifest["segmentation_experiment"], indent=2), flush=True)


if __name__ == "__main__":
    main()
