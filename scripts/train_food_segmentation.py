"""Compare SegFormer-B0 and DeepLabV3+-MobileNet on UECFoodPixComplete."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from ritmagula.food_models import (  # noqa: E402
    build_deeplabv3_mobilenet,
    build_segformer_b0,
    segmentation_logits,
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


def evaluate(model, loader, device: str) -> dict[str, float]:
    import torch
    import torch.nn.functional as F

    confusion = np.zeros((CLASS_COUNT, CLASS_COUNT), dtype=np.int64)
    model.eval()
    with torch.inference_mode():
        for images, targets in loader:
            logits = segmentation_logits(model, images.to(device))
            logits = F.interpolate(logits, targets.shape[-2:], mode="bilinear", align_corners=False)
            predicted = torch.argmax(logits, dim=1).cpu().numpy().reshape(-1)
            truth = targets.numpy().reshape(-1)
            valid = (truth >= 0) & (truth < CLASS_COUNT)
            counts = np.bincount(CLASS_COUNT * truth[valid] + predicted[valid], minlength=CLASS_COUNT**2)
            confusion += counts.reshape(CLASS_COUNT, CLASS_COUNT)
    return segmentation_metrics(confusion)


def train_candidate(name: str, development: list, calibration: list, epochs: int):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    torch.manual_seed(17)
    random.seed(17)
    model = build_segformer_b0(CLASS_COUNT) if name == "segformer_b0" else build_deeplabv3_mobilenet(CLASS_COUNT)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    train_loader = DataLoader(SegmentationDataset(development, True), batch_size=2, shuffle=True, num_workers=0)
    calibration_loader = DataLoader(SegmentationDataset(calibration, False), batch_size=2, shuffle=False, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-3)
    best_state, best_metrics = None, {"miou": -1.0}
    for epoch in range(epochs):
        model.train()
        for images, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = segmentation_logits(model, images.to(device))
            logits = F.interpolate(logits, targets.shape[-2:], mode="bilinear", align_corners=False)
            loss = F.cross_entropy(logits, targets.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        metrics = evaluate(model, calibration_loader, device)
        print(f"{name} epoch={epoch + 1} calibration={metrics}", flush=True)
        if metrics["miou"] > best_metrics["miou"]:
            best_metrics = metrics
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.cpu(), best_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=PROJECT / "data")
    parser.add_argument("--artifact-dir", type=Path, default=PROJECT / "artifacts" / "food")
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    provenance_path = args.data_root / "manifests" / "uecfoodpixcomplete.json"
    manifest = load_natural_manifest(provenance_path)
    train_image, train_mask = locate_split(Path(manifest["extracted_path"]), "train")
    test_image, test_mask = locate_split(Path(manifest["extracted_path"]), "test")
    development, calibration = grouped_development_calibration(pairs(train_image, train_mask))
    test = pairs(test_image, test_mask)
    candidates = {}
    for name in ["segformer_b0", "deeplabv3_mobilenet"]:
        candidates[name] = train_candidate(name, development, calibration, args.epochs)
    selected_name, (selected_model, selected_calibration) = max(candidates.items(), key=lambda item: item[1][1]["miou"])

    from torch.utils.data import DataLoader
    import torch

    test_metrics = evaluate(selected_model, DataLoader(SegmentationDataset(test, False), batch_size=2), "cpu")
    gates = {"miou_gte_0_50": test_metrics["miou"] >= 0.50, "macro_dice_gte_0_60": test_metrics["macro_dice"] >= 0.60}
    experiment_dir = args.artifact_dir / "experiments"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    path = experiment_dir / f"{selected_name}.onnx"
    dummy = torch.zeros(1, 3, 384, 384)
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
    food_manifest_path = args.artifact_dir / "manifest.json"
    food_manifest = json.loads(food_manifest_path.read_text(encoding="utf-8"))
    food_manifest["dataset_manifests"] = sorted(set(food_manifest["dataset_manifests"] + [str(provenance_path.resolve())]))
    food_manifest["segmentation_experiment"] = {
        "selected": selected_name,
        "candidate_calibration_metrics": {name: result[1] for name, result in candidates.items()},
        "test_metrics": test_metrics,
        "release_gates": gates,
        "artifact": {"path": str(path.relative_to(args.artifact_dir)), "sha256": sha256(path), "bytes": path.stat().st_size},
    }
    if all(gates.values()):
        promoted = args.artifact_dir / "segmenter.onnx"
        promoted.write_bytes(path.read_bytes())
        food_manifest["files"]["segmenter"] = {"path": promoted.name, "sha256": sha256(promoted), "bytes": promoted.stat().st_size}
        food_manifest["model_versions"]["segmenter"] = f"uec-{selected_name}-2.0.0"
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
