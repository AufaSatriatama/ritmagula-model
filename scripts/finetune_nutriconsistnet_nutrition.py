"""Participant-safe fine-tuning of the natural Nutrition5k initialization.

The final ResNet stage and residual head adapt to CGMacros. Cached predictions
from the untouched Nutrition5k checkpoint anchor mass and nutrient density,
because CGMacros has no measured food mass. Candidate selection is calibration
only; the nine held-out participants stay locked unless ``--unlock-test`` is
explicitly supplied after configuration freeze.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))

from train_dino_token_nutrition import target_metrics  # noqa: E402
from train_food_nutrition import load_samples, participant_split, train_head  # noqa: E402
from ritmagula.food_models import CGMacrosNutritionRegressor, cgmacros_nutrition_loss  # noqa: E402
from ritmagula.provenance import load_natural_manifest, sha256_file  # noqa: E402


class FineTuneDataset:
    def __init__(self, samples, indices: np.ndarray, train: bool, size: int):
        self.samples = samples
        self.indices = indices
        self.train = train
        self.size = size

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        import torch
        from torchvision import transforms as T

        sample_index = int(self.indices[index])
        sample = self.samples[sample_index]
        if self.train:
            transform = T.Compose(
                [
                    T.RandomResizedCrop(self.size, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
                    T.RandomHorizontalFlip(),
                    T.RandomRotation(8),
                    T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
                    T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
        else:
            transform = T.Compose(
                [
                    T.Resize(round(self.size / 0.875)),
                    T.CenterCrop(self.size),
                    T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
        with Image.open(sample.image_path) as image:
            tensor = transform(image.convert("RGB"))
        return tensor, torch.tensor(sample.targets, dtype=torch.float32), sample_index


def build_model(checkpoint: dict, residual_head) -> CGMacrosNutritionRegressor:
    model = CGMacrosNutritionRegressor()
    model.load_nutrition5k_checkpoint(checkpoint)
    model.cg_head.load_state_dict(residual_head.state_dict())
    # Keep the mass/density projections frozen. Only the highest semantic
    # stage and common trunk adapt, with explicit distillation anchors below.
    for parameter in model.backbone.layer4.parameters():
        parameter.requires_grad = True
    for parameter in model.trunk.parameters():
        parameter.requires_grad = True
    for parameter in model.cg_head.parameters():
        parameter.requires_grad = True
    return model


def predict(model, loader):
    import torch

    outputs, targets, indices = [], [], []
    model.eval()
    with torch.inference_mode():
        for images, batch_targets, batch_indices in loader:
            outputs.append(model(images).cpu().numpy())
            targets.append(batch_targets.numpy())
            indices.append(batch_indices.numpy())
    return tuple(np.concatenate(value) for value in [outputs, targets, indices])


def nutrition_metrics(output: np.ndarray, targets: np.ndarray) -> dict:
    natural = np.maximum(np.expm1(output[:, 1:5]), 0)
    return target_metrics(natural, targets)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=PROJECT / "data")
    parser.add_argument(
        "--feature-cache",
        type=Path,
        default=PROJECT / "data" / "processed" / "cgmacros_nutriconsistnet_features.npz",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT / "artifacts" / "food" / "experiments" / "nutrition_nutriconsist_finetuned.pt",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--size", type=int, default=256, choices=[224, 256, 320])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--unlock-test", action="store_true")
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    torch.set_num_threads(max(1, min(args.threads, torch.get_num_threads())))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cg_manifest = load_natural_manifest(args.data_root / "manifests" / "cgmacros.json")
    checkpoint_manifest = json.loads(
        (args.data_root / "manifests" / "nutrition5k_checkpoint.json").read_text(encoding="utf-8")
    )
    if checkpoint_manifest.get("synthetic") is not False:
        raise ValueError("synthetic checkpoint prohibited")
    source_checkpoint = Path(checkpoint_manifest["raw_path"])
    if sha256_file(source_checkpoint) != checkpoint_manifest["sha256"]:
        raise ValueError("Nutrition5k checkpoint checksum changed")
    samples, bio, qa = load_samples(Path(cg_manifest["extracted_path"]))
    assignments = participant_split(bio)
    split = np.asarray([assignments[sample.participant_id] for sample in samples])
    development = np.where(split == "development")[0]
    calibration = np.where(split == "calibration")[0]
    test = np.where(split == "test")[0]
    with np.load(args.feature_cache, allow_pickle=False) as cached:
        latent = cached["latent"].astype(np.float32)
        reference_mass = cached["mass"].astype(np.float32)
        reference_nutrients = cached["pretrained"].astype(np.float32)
        cached_targets = cached["targets"].astype(np.float32)
    actual_targets = np.asarray([sample.targets for sample in samples], dtype=np.float32)
    if len(latent) != len(samples) or not np.array_equal(cached_targets, actual_targets):
        raise ValueError("verified NutriConsistNet feature cache does not match CGMacros samples")
    initial_head = train_head(
        latent,
        reference_mass,
        reference_nutrients,
        cached_targets,
        split.tolist(),
        args.seed,
    )
    source_state = torch.load(source_checkpoint, map_location="cpu", weights_only=True)
    model = build_model(source_state, initial_head)
    train_loader = DataLoader(
        FineTuneDataset(samples, development, True, args.size),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        generator=torch.Generator().manual_seed(args.seed),
    )
    calibration_loader = DataLoader(
        FineTuneDataset(samples, calibration, False, args.size),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
    )
    backbone_parameters = [
        parameter
        for module in [model.backbone.layer4, model.trunk]
        for parameter in module.parameters()
        if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_parameters, "lr": 1e-5},
            {"params": model.cg_head.parameters(), "lr": 2e-4},
        ],
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    ref_mass_tensor = torch.from_numpy(reference_mass)
    ref_nutrient_tensor = torch.from_numpy(reference_nutrients)
    best_score = math.inf
    best_state = None
    best_metrics = None
    patience = 0
    history = []
    for epoch in range(args.epochs):
        started = time.perf_counter()
        losses = []
        model.train()
        for images, targets, batch_indices in train_loader:
            optimizer.zero_grad(set_to_none=True)
            latent_batch, mass = model.encode(images)
            base_nutrients = model.pretrained_nutrients(latent_batch, mass)
            output = model.predict_from_latent(latent_batch, mass)
            task_loss, _ = cgmacros_nutrition_loss(output, targets)
            mass_anchor = F.smooth_l1_loss(
                torch.log1p(mass), torch.log1p(ref_mass_tensor[batch_indices])
            )
            density_anchor = F.smooth_l1_loss(
                torch.log1p(base_nutrients), torch.log1p(ref_nutrient_tensor[batch_indices])
            )
            loss = task_loss + 0.50 * mass_anchor + 0.25 * density_anchor
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        output, targets, _ = predict(model, calibration_loader)
        metrics = nutrition_metrics(output, targets)
        score = metrics["per_target"]["calories"]["mae"]
        record = {
            "epoch": epoch + 1,
            "loss": float(np.mean(losses)),
            "seconds": time.perf_counter() - started,
            "calibration": metrics,
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if score < best_score - 0.25:
            best_score = score
            best_metrics = metrics
            best_state = {
                name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            }
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, args.checkpoint)
            patience = 0
        else:
            patience += 1
        if epoch >= 4 and patience >= 4:
            break
    if best_state is None:
        raise RuntimeError("fine-tuning did not produce a checkpoint")
    report = {
        "model": "NutriConsistNet Nutrition5k checkpoint + CGMacros residual",
        "synthetic": False,
        "configuration": {
            "size": args.size,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "trainable": ["backbone.layer4", "trunk", "cg_head"],
            "mass_density_anchor_weights": [0.50, 0.25],
            "non_generative_augmentation_only": True,
        },
        "selection": {"calibration": best_metrics},
        "history": history,
        "checkpoint": str(args.checkpoint.resolve()),
        "source_checkpoint_sha256": checkpoint_manifest["sha256"],
        "test_locked": not args.unlock_test,
        "data_qa": qa,
    }
    if args.unlock_test:
        model.load_state_dict(best_state)
        test_loader = DataLoader(
            FineTuneDataset(samples, test, False, args.size),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
        )
        output, targets, _ = predict(model, test_loader)
        test_metrics = nutrition_metrics(output, targets)
        calorie = test_metrics["per_target"]["calories"]
        report["test"] = test_metrics
        report["test_reused_after_prior_candidates"] = True
        report["gates_without_interval"] = {
            "calorie_mae_lte_120": calorie["mae"] <= 120,
            "calorie_mape_lte_0_30": calorie["mape"] <= 0.30,
            "calorie_absolute_bias_lte_30": abs(calorie["bias"]) <= 30,
        }
    output_path = PROJECT / "reports" / "nutrition_nutriconsist_finetune_metrics.json"
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
