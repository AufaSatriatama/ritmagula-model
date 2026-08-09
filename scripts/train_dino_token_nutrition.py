"""Train a spatial token head on natural CGMacros food photographs.

The DINOv2 encoder remains frozen and was pretrained on natural images.  A
small convolutional token head learns coarse plate composition and portion
extent from its 16x16 patch grid. Model selection uses participant-held-out
CGMacros calibration data; test participants remain locked unless explicitly
requested after freezing the candidate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))

from train_food_nutrition import load_samples, participant_split  # noqa: E402
from ritmagula.provenance import load_natural_manifest  # noqa: E402


MODEL_ID = "facebook/dinov2-small"
FEATURE_VERSION = "dinov2-small-all-tokens-224-fp16-v1"
TARGET_NAMES = ["calories", "carbohydrate", "protein", "fat"]


def feature_signature(samples, manifest_sha: str) -> str:
    digest = hashlib.sha256()
    digest.update(FEATURE_VERSION.encode())
    digest.update(manifest_sha.encode())
    for sample in samples:
        digest.update(str(sample.image_path).encode("utf-8"))
        digest.update(np.asarray(sample.targets, dtype=np.float32).tobytes())
    return digest.hexdigest()


class ImageDataset:
    def __init__(self, samples, start: int = 0):
        self.samples = samples
        self.start = start

    def __len__(self):
        return len(self.samples) - self.start

    def __getitem__(self, index):
        from torchvision import transforms as T

        sample = self.samples[self.start + index]
        transform = T.Compose(
            [
                T.Resize(256),
                T.CenterCrop(224),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        with Image.open(sample.image_path) as image:
            return transform(image.convert("RGB"))


def extract_tokens(samples, manifest_sha: str, path: Path, workers: int, threads: int) -> np.memmap:
    import torch
    from torch.utils.data import DataLoader
    from transformers import Dinov2Model

    signature = feature_signature(samples, manifest_sha)
    metadata_path = path.with_suffix(path.suffix + ".json")
    partial_path = path.with_suffix(path.suffix + ".partial.npy")
    expected_shape = (len(samples), 257, 384)
    if path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        cached = np.load(path, mmap_mode="r", allow_pickle=False)
        if metadata.get("signature") == signature and tuple(cached.shape) == expected_shape:
            print(f"loaded verified DINO token cache: {path}", flush=True)
            return cached

    progress_path = path.with_suffix(path.suffix + ".progress.json")
    start = 0
    if partial_path.is_file() and progress_path.is_file():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        partial = np.load(partial_path, mmap_mode="r+", allow_pickle=False)
        if progress.get("signature") == signature and tuple(partial.shape) == expected_shape:
            start = int(progress.get("completed", 0))
            print(f"resuming DINO token extraction at {start}/{len(samples)}", flush=True)
        else:
            partial_path.unlink()
            progress_path.unlink()
    if not partial_path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = np.lib.format.open_memmap(partial_path, mode="w+", dtype=np.float16, shape=expected_shape)
    else:
        partial = np.load(partial_path, mmap_mode="r+", allow_pickle=False)

    torch.set_num_threads(max(1, min(threads, torch.get_num_threads())))
    model = Dinov2Model.from_pretrained(MODEL_ID, local_files_only=True).eval()
    loader = DataLoader(
        ImageDataset(samples, start),
        batch_size=16,
        shuffle=False,
        num_workers=workers,
        persistent_workers=workers > 0,
    )
    completed = start
    with torch.inference_mode():
        for images in loader:
            tokens = model(pixel_values=images).last_hidden_state.cpu().numpy().astype(np.float16)
            partial[completed : completed + len(tokens)] = tokens
            completed += len(tokens)
            partial.flush()
            progress_path.write_text(
                json.dumps({"signature": signature, "completed": completed}) + "\n",
                encoding="utf-8",
            )
            if completed % 160 == 0 or completed == len(samples):
                print(f"DINO token encoded {completed}/{len(samples)}", flush=True)
    del partial
    partial_path.replace(path)
    metadata_path.write_text(
        json.dumps(
            {
                "signature": signature,
                "feature_version": FEATURE_VERSION,
                "model": MODEL_ID,
                "shape": list(expected_shape),
                "dtype": "float16",
                "synthetic": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if progress_path.exists():
        progress_path.unlink()
    return np.load(path, mmap_mode="r", allow_pickle=False)


def target_metrics(predicted: np.ndarray, targets: np.ndarray) -> dict[str, object]:
    error = predicted - targets
    per_target = {}
    for index, name in enumerate(TARGET_NAMES):
        per_target[name] = {
            "mae": float(np.mean(np.abs(error[:, index]))),
            "mape": float(np.mean(np.abs(error[:, index]) / np.maximum(targets[:, index], 1))),
            "bias": float(np.mean(error[:, index])),
        }
    return {"n": len(targets), "per_target": per_target}


def build_head():
    import torch

    class TokenHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_projection = torch.nn.Sequential(
                torch.nn.Conv2d(384, 96, 1),
                torch.nn.SiLU(),
                torch.nn.Conv2d(96, 96, 3, padding=1, groups=96),
                torch.nn.SiLU(),
                torch.nn.Conv2d(96, 128, 1),
                torch.nn.SiLU(),
            )
            self.cls_projection = torch.nn.Sequential(
                torch.nn.LayerNorm(384),
                torch.nn.Linear(384, 128),
                torch.nn.SiLU(),
            )
            self.trunk = torch.nn.Sequential(
                torch.nn.Linear(384, 256),
                torch.nn.SiLU(),
                torch.nn.Dropout(0.25),
                torch.nn.Linear(256, 128),
                torch.nn.SiLU(),
            )
            self.regression = torch.nn.Linear(128, 8)
            self.calorie_bins = torch.nn.Linear(128, 20)

        def forward(self, tokens):
            cls = self.cls_projection(tokens[:, 0])
            side = math.isqrt(tokens.shape[1] - 1)
            if side * side != tokens.shape[1] - 1:
                raise ValueError("DINO patch token count is not square")
            patches = tokens[:, 1:].transpose(1, 2).reshape(-1, 384, side, side)
            spatial = self.patch_projection(patches)
            pooled = torch.cat(
                [cls, spatial.mean(dim=(2, 3)), spatial.amax(dim=(2, 3))],
                dim=1,
            )
            latent = self.trunk(pooled)
            return self.regression(latent), self.calorie_bins(latent)

    return TokenHead()


def predict(head, tokens: np.ndarray, indices: np.ndarray, batch_size: int = 64):
    import torch

    regression, bins = [], []
    head.eval()
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            batch = torch.from_numpy(np.asarray(tokens[indices[start : start + batch_size]], dtype=np.float32))
            batch_regression, batch_bins = head(batch)
            regression.append(batch_regression.numpy())
            bins.append(batch_bins.numpy())
    return np.concatenate(regression), np.concatenate(bins)


def train_seed(tokens, targets, split, seed: int, epochs: int):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    development = np.where(split == "development")[0]
    calibration = np.where(split == "calibration")[0]
    head = build_head()
    with torch.no_grad():
        median = torch.from_numpy(np.median(np.log1p(targets[development]), axis=0).astype(np.float32))
        head.regression.bias[:4].copy_(median)
        head.regression.bias[4:].fill_(0.0)
    optimizer = torch.optim.AdamW(head.parameters(), lr=8e-4, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    dataset = TensorDataset(torch.from_numpy(development))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=32, shuffle=True, generator=generator)
    best_state = None
    best_metrics = None
    best_score = math.inf
    patience = 0
    target_tensor = torch.from_numpy(targets.astype(np.float32))
    for epoch in range(epochs):
        head.train()
        losses = []
        for (batch_indices,) in loader:
            batch_tokens = torch.from_numpy(
                np.asarray(tokens[batch_indices.numpy()], dtype=np.float32)
            )
            batch_targets = target_tensor[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            output, calorie_logits = head(batch_tokens)
            means, log_variances = output[:, :4], torch.clamp(output[:, 4:], -6, 5)
            log_targets = torch.log1p(batch_targets)
            heteroscedastic = 0.5 * (
                torch.exp(-log_variances) * (means - log_targets) ** 2 + log_variances
            ).mean()
            natural = torch.expm1(means).clamp(min=0)
            atwater = 4 * natural[:, 1] + 4 * natural[:, 2] + 9 * natural[:, 3]
            consistency = F.smooth_l1_loss(natural[:, 0], atwater) / 100.0
            bin_labels = torch.clamp((batch_targets[:, 0] / 150).long(), 0, 19)
            classification = F.cross_entropy(calorie_logits, bin_labels)
            loss = heteroscedastic + 0.08 * consistency + 0.15 * classification
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        regression, bin_logits = predict(head, tokens, calibration)
        regression_natural = np.maximum(np.expm1(regression[:, :4]), 0)
        probabilities = np.exp(bin_logits - bin_logits.max(axis=1, keepdims=True))
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        bin_expectation = probabilities @ ((np.arange(20) + 0.5) * 150)
        blends = {}
        for blend in [0.0, 0.25, 0.5, 0.75, 1.0]:
            prediction = regression_natural.copy()
            prediction[:, 0] = (1 - blend) * prediction[:, 0] + blend * bin_expectation
            blends[str(blend)] = target_metrics(prediction, targets[calibration])
        selected_blend, metrics = min(
            blends.items(),
            key=lambda item: item[1]["per_target"]["calories"]["mae"],
        )
        score = metrics["per_target"]["calories"]["mae"]
        print(
            f"seed={seed} epoch={epoch + 1}/{epochs} loss={np.mean(losses):.4f} "
            f"calorie_mae={score:.3f} blend={selected_blend}",
            flush=True,
        )
        if score < best_score - 0.25:
            best_score = score
            best_metrics = metrics
            best_state = {name: value.detach().clone() for name, value in head.state_dict().items()}
            best_blend = float(selected_blend)
            patience = 0
        else:
            patience += 1
        if epoch >= 14 and patience >= 10:
            break
    if best_state is None:
        raise RuntimeError("token nutrition training produced no checkpoint")
    head.load_state_dict(best_state)
    return head, best_blend, best_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=PROJECT / "data")
    parser.add_argument(
        "--cache",
        type=Path,
        default=PROJECT / "data" / "processed" / "cgmacros_dinov2_tokens.npy",
    )
    parser.add_argument("--artifact-dir", type=Path, default=PROJECT / "artifacts" / "food" / "experiments")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seeds", type=int, default=1, choices=[1, 3])
    parser.add_argument("--unlock-test", action="store_true")
    args = parser.parse_args()
    manifest = load_natural_manifest(args.data_root / "manifests" / "cgmacros.json")
    samples, bio, qa = load_samples(Path(manifest["extracted_path"]))
    assignments = participant_split(bio)
    split = np.asarray([assignments[sample.participant_id] for sample in samples])
    targets = np.asarray([sample.targets for sample in samples], dtype=np.float32)
    tokens = extract_tokens(
        samples,
        manifest["sha256"],
        args.cache,
        args.workers,
        args.threads,
    )
    seeds = [17, 43, 89][: args.seeds]
    candidates = []
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    import torch

    for seed in seeds:
        head, blend, calibration = train_seed(tokens, targets, split, seed, args.epochs)
        path = args.artifact_dir / f"nutrition_dino_token_seed_{seed}.pt"
        torch.save(head.state_dict(), path)
        candidates.append({"seed": seed, "blend": blend, "calibration": calibration, "path": str(path)})
    selected = min(
        candidates,
        key=lambda item: item["calibration"]["per_target"]["calories"]["mae"],
    )
    report = {
        "model": MODEL_ID,
        "feature_version": FEATURE_VERSION,
        "synthetic": False,
        "selection": selected,
        "all_seeds": candidates,
        "test_locked": not args.unlock_test,
        "data_qa": qa,
    }
    if args.unlock_test:
        selected_head = build_head()
        selected_head.load_state_dict(torch.load(selected["path"], map_location="cpu", weights_only=True))
        test = np.where(split == "test")[0]
        regression, bin_logits = predict(selected_head, tokens, test)
        prediction = np.maximum(np.expm1(regression[:, :4]), 0)
        probabilities = np.exp(bin_logits - bin_logits.max(axis=1, keepdims=True))
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        bin_expectation = probabilities @ ((np.arange(20) + 0.5) * 150)
        prediction[:, 0] = (
            (1 - selected["blend"]) * prediction[:, 0]
            + selected["blend"] * bin_expectation
        )
        report["test"] = target_metrics(prediction, targets[test])
        report["test_reused_after_prior_candidates"] = True
    output = PROJECT / "reports" / "nutrition_dino_token_metrics.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
