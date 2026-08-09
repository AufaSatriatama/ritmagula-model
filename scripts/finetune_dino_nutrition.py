"""Fine-tune the final DINOv2 blocks for CGMacros nutrition estimation.

Only natural-image pretraining and participant-split CGMacros labels are used.
The nine test participants remain locked unless ``--unlock-test`` is supplied
after a candidate has been frozen on development/calibration data.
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

from train_dino_token_nutrition import (  # noqa: E402
    MODEL_ID,
    build_head,
    target_metrics,
)
from train_food_nutrition import load_samples, participant_split  # noqa: E402
from ritmagula.provenance import load_natural_manifest  # noqa: E402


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
                    T.RandomResizedCrop(self.size, scale=(0.72, 1.0), ratio=(0.85, 1.15)),
                    T.RandomHorizontalFlip(),
                    T.RandomRotation(8),
                    T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
                    T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
        else:
            resize = round(self.size / 0.875)
            transform = T.Compose(
                [
                    T.Resize(resize),
                    T.CenterCrop(self.size),
                    T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
        with Image.open(sample.image_path) as image:
            tensor = transform(image.convert("RGB"))
        return tensor, torch.tensor(sample.targets, dtype=torch.float32), sample_index


def build_model(token_head_path: Path, trainable_blocks: int):
    import torch
    from transformers import Dinov2Model

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = Dinov2Model.from_pretrained(MODEL_ID, local_files_only=True)
            self.head = build_head()
            self.head.load_state_dict(torch.load(token_head_path, map_location="cpu", weights_only=True))
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False
            for block in self.encoder.encoder.layer[-trainable_blocks:]:
                for parameter in block.parameters():
                    parameter.requires_grad = True
            for parameter in self.encoder.layernorm.parameters():
                parameter.requires_grad = True

        def forward(self, images):
            tokens = self.encoder(pixel_values=images).last_hidden_state
            return self.head(tokens)

    return Model()


def predictions(model, loader):
    import torch

    regressions, logits, targets, indices = [], [], [], []
    model.eval()
    with torch.inference_mode():
        for images, batch_targets, batch_indices in loader:
            regression, calorie_logits = model(images)
            regressions.append(regression.cpu().numpy())
            logits.append(calorie_logits.cpu().numpy())
            targets.append(batch_targets.numpy())
            indices.append(batch_indices.numpy())
    return tuple(np.concatenate(value) for value in [regressions, logits, targets, indices])


def blended_metrics(regression, logits, targets):
    natural = np.maximum(np.expm1(regression[:, :4]), 0)
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    bin_expectation = probabilities @ ((np.arange(20) + 0.5) * 150)
    candidates = {}
    for blend in [0.0, 0.25, 0.5, 0.75, 1.0]:
        prediction = natural.copy()
        prediction[:, 0] = (1 - blend) * prediction[:, 0] + blend * bin_expectation
        candidates[str(blend)] = {
            "metrics": target_metrics(prediction, targets),
            "prediction": prediction,
        }
    key, selected = min(
        candidates.items(),
        key=lambda item: item[1]["metrics"]["per_target"]["calories"]["mae"],
    )
    return float(key), selected["metrics"], selected["prediction"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=PROJECT / "data")
    parser.add_argument(
        "--token-head",
        type=Path,
        default=PROJECT / "artifacts" / "food" / "experiments" / "nutrition_dino_token_seed_17.pt",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT / "artifacts" / "food" / "experiments" / "nutrition_dino_finetuned.pt",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--size", type=int, default=168, choices=[168, 196, 224])
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--trainable-blocks", type=int, default=2, choices=[1, 2, 3])
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--unlock-test", action="store_true")
    args = parser.parse_args()
    if not args.token_head.is_file():
        raise FileNotFoundError(f"frozen token head not found: {args.token_head}")

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    torch.set_num_threads(max(1, min(args.threads, torch.get_num_threads())))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    manifest = load_natural_manifest(args.data_root / "manifests" / "cgmacros.json")
    samples, bio, qa = load_samples(Path(manifest["extracted_path"]))
    assignments = participant_split(bio)
    split = np.asarray([assignments[sample.participant_id] for sample in samples])
    development = np.where(split == "development")[0]
    calibration = np.where(split == "calibration")[0]
    test = np.where(split == "test")[0]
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
    model = build_model(args.token_head, args.trainable_blocks)
    encoder_parameters = [parameter for parameter in model.encoder.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_parameters, "lr": 1e-5},
            {"params": model.head.parameters(), "lr": 2e-4},
        ],
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    best_state = None
    best_metrics = None
    best_score = math.inf
    best_blend = 0.0
    patience = 0
    history = []
    for epoch in range(args.epochs):
        started = time.perf_counter()
        model.train()
        losses = []
        for images, targets, _ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            output, calorie_logits = model(images)
            means, log_variances = output[:, :4], torch.clamp(output[:, 4:], -6, 5)
            log_targets = torch.log1p(targets)
            heteroscedastic = 0.5 * (
                torch.exp(-log_variances) * (means - log_targets) ** 2 + log_variances
            ).mean()
            natural = torch.expm1(means).clamp(min=0)
            atwater = 4 * natural[:, 1] + 4 * natural[:, 2] + 9 * natural[:, 3]
            consistency = F.smooth_l1_loss(natural[:, 0], atwater) / 100.0
            bin_labels = torch.clamp((targets[:, 0] / 150).long(), 0, 19)
            classification = F.cross_entropy(calorie_logits, bin_labels)
            loss = heteroscedastic + 0.08 * consistency + 0.15 * classification
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        regression, logits, targets, _ = predictions(model, calibration_loader)
        blend, metrics, _ = blended_metrics(regression, logits, targets)
        score = metrics["per_target"]["calories"]["mae"]
        record = {
            "epoch": epoch + 1,
            "loss": float(np.mean(losses)),
            "seconds": time.perf_counter() - started,
            "blend": blend,
            "calibration": metrics,
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if score < best_score - 0.25:
            best_score = score
            best_metrics = metrics
            best_blend = blend
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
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
    model.load_state_dict(best_state)
    report = {
        "model": MODEL_ID,
        "synthetic": False,
        "configuration": {
            "size": args.size,
            "batch_size": args.batch_size,
            "trainable_blocks": args.trainable_blocks,
            "seed": args.seed,
            "non_generative_augmentation_only": True,
        },
        "selection": {"blend": best_blend, "calibration": best_metrics},
        "history": history,
        "checkpoint": str(args.checkpoint),
        "test_locked": not args.unlock_test,
        "data_qa": qa,
    }
    if args.unlock_test:
        test_loader = DataLoader(
            FineTuneDataset(samples, test, False, args.size),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
        )
        regression, logits, targets, _ = predictions(model, test_loader)
        # Freeze the blend selected on calibration rather than re-selecting it on test.
        natural = np.maximum(np.expm1(regression[:, :4]), 0)
        probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        expectation = probabilities @ ((np.arange(20) + 0.5) * 150)
        natural[:, 0] = (1 - best_blend) * natural[:, 0] + best_blend * expectation
        report["test"] = target_metrics(natural, targets)
        report["test_reused_after_prior_candidates"] = True
    output = PROJECT / "reports" / "nutrition_dino_finetune_metrics.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
