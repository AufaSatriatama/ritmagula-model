"""Natural-image DINOv2 feature benchmark for CGMacros nutrition regression."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))

from train_food_nutrition import (  # noqa: E402
    MealDataset,
    load_samples,
    participant_split,
)
from ritmagula.provenance import load_natural_manifest  # noqa: E402


MODEL_ID = "facebook/dinov2-small"
MODEL_REVISION = "main"
FEATURE_VERSION = "dinov2-small-cls-224-v1"


class DinoDataset:
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from torchvision import transforms as T

        sample = self.samples[index]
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


def signature(samples, manifest_sha: str) -> str:
    digest = hashlib.sha256()
    digest.update(FEATURE_VERSION.encode())
    digest.update(manifest_sha.encode())
    for sample in samples:
        digest.update(str(sample.image_path).encode("utf-8"))
        digest.update(np.asarray(sample.targets, dtype=np.float32).tobytes())
    return digest.hexdigest()


def extract(samples, cache_path: Path, expected_signature: str, workers: int):
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cached:
            if str(cached["signature"].item()) == expected_signature:
                print(f"loaded verified DINO feature cache: {cache_path}", flush=True)
                return cached["features"]
    import torch
    from torch.utils.data import DataLoader
    from transformers import Dinov2Model

    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = Dinov2Model.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        local_files_only=True,
    ).eval()
    loader = DataLoader(
        DinoDataset(samples),
        batch_size=16,
        shuffle=False,
        num_workers=workers,
        persistent_workers=workers > 0,
    )
    features = []
    with torch.inference_mode():
        for batch_index, images in enumerate(loader, start=1):
            output = model(pixel_values=images)
            features.append(output.last_hidden_state[:, 0].cpu().numpy())
            if batch_index % 10 == 0:
                print(f"DINO encoded {min(batch_index * 16, len(samples))}/{len(samples)}", flush=True)
    result = np.concatenate(features).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        signature=np.asarray(expected_signature),
        features=result,
    )
    return result


def metrics(predicted: np.ndarray, targets: np.ndarray) -> dict[str, list[float]]:
    error = predicted - targets
    return {
        "mae": np.mean(np.abs(error), axis=0).tolist(),
        "mape": np.mean(np.abs(error) / np.maximum(targets, 1), axis=0).tolist(),
        "bias": np.mean(error, axis=0).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=PROJECT / "data")
    parser.add_argument(
        "--cache",
        type=Path,
        default=PROJECT / "data" / "processed" / "cgmacros_dinov2_features.npz",
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--unlock-test", action="store_true")
    args = parser.parse_args()
    manifest = load_natural_manifest(args.data_root / "manifests" / "cgmacros.json")
    samples, bio, qa = load_samples(Path(manifest["extracted_path"]))
    assignments = participant_split(bio)
    split = np.asarray([assignments[sample.participant_id] for sample in samples])
    targets = np.asarray([sample.targets for sample in samples], dtype=np.float32)
    features = extract(samples, args.cache, signature(samples, manifest["sha256"]), args.workers)
    development = split == "development"
    calibration = split == "calibration"
    candidates = []
    for alpha in [1.0, 10.0, 100.0, 1000.0]:
        for log_target in [False, True]:
            model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            model.fit(features[development], np.log1p(targets[development]) if log_target else targets[development])
            predicted = model.predict(features[calibration])
            if log_target:
                predicted = np.expm1(predicted)
            predicted = np.maximum(predicted, 0)
            result = metrics(predicted, targets[calibration])
            candidates.append(
                {
                    "alpha": alpha,
                    "log_target": log_target,
                    "calibration": result,
                    "model": model,
                }
            )
            print(json.dumps({key: value for key, value in candidates[-1].items() if key != "model"}), flush=True)
    selected = min(candidates, key=lambda item: item["calibration"]["mae"][0])
    report = {
        "model": MODEL_ID,
        "feature_version": FEATURE_VERSION,
        "synthetic": False,
        "selection": {key: value for key, value in selected.items() if key != "model"},
        "test_locked": not args.unlock_test,
        "data_qa": qa,
    }
    if args.unlock_test:
        test = split == "test"
        predicted = selected["model"].predict(features[test])
        if selected["log_target"]:
            predicted = np.expm1(predicted)
        report["test"] = metrics(np.maximum(predicted, 0), targets[test])
        report["test_reused_after_prior_candidates"] = True
    output = PROJECT / "reports" / "nutrition_dinov2_benchmark.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
