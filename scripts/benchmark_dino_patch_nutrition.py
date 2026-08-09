"""Benchmark spatial DINOv2 features for natural-image nutrition regression.

Unlike a CLS-only benchmark, this preserves coarse spatial and dispersion
statistics from all 16x16 patch tokens so the regressor can use visible portion
extent. Candidate selection uses CGMacros calibration participants only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))

from train_food_nutrition import load_samples, participant_split  # noqa: E402
from ritmagula.provenance import load_natural_manifest  # noqa: E402


MODEL_ID = "facebook/dinov2-small"
FEATURE_VERSION = "dinov2-small-cls-global-spatial-224-v1"


class ImageDataset:
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from torchvision import transforms as T

        transform = T.Compose(
            [
                T.Resize(256),
                T.CenterCrop(224),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        with Image.open(self.samples[index].image_path) as image:
            return transform(image.convert("RGB"))


def signature(samples, manifest_sha: str) -> str:
    digest = hashlib.sha256()
    digest.update(FEATURE_VERSION.encode())
    digest.update(manifest_sha.encode())
    for sample in samples:
        digest.update(str(sample.image_path).encode("utf-8"))
        digest.update(np.asarray(sample.targets, dtype=np.float32).tobytes())
    return digest.hexdigest()


def pooled_tokens(hidden: np.ndarray) -> np.ndarray:
    """CLS, global mean/std/max, and 2x2 spatial means (8 x hidden width)."""
    cls = hidden[:, 0]
    patches = hidden[:, 1:]
    side = round(np.sqrt(patches.shape[1]))
    if side * side != patches.shape[1]:
        raise ValueError("DINO patch token count is not square")
    grid = patches.reshape(len(patches), side, side, patches.shape[-1])
    half = side // 2
    quadrants = [
        grid[:, :half, :half].mean(axis=(1, 2)),
        grid[:, :half, half:].mean(axis=(1, 2)),
        grid[:, half:, :half].mean(axis=(1, 2)),
        grid[:, half:, half:].mean(axis=(1, 2)),
    ]
    return np.concatenate(
        [cls, patches.mean(1), patches.std(1), patches.max(1), *quadrants],
        axis=1,
    ).astype(np.float32)


def extract(samples, cache: Path, expected_signature: str, workers: int, threads: int) -> np.ndarray:
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as saved:
            if str(saved["signature"].item()) == expected_signature:
                print(f"loaded verified spatial DINO cache: {cache}", flush=True)
                return saved["features"]
    import torch
    from torch.utils.data import DataLoader
    from transformers import Dinov2Model

    torch.set_num_threads(max(1, min(threads, torch.get_num_threads())))
    model = Dinov2Model.from_pretrained(MODEL_ID, local_files_only=True).eval()
    loader = DataLoader(
        ImageDataset(samples),
        batch_size=16,
        shuffle=False,
        num_workers=workers,
        persistent_workers=workers > 0,
    )
    features = []
    with torch.inference_mode():
        for batch_index, images in enumerate(loader, start=1):
            hidden = model(pixel_values=images).last_hidden_state.cpu().numpy()
            features.append(pooled_tokens(hidden))
            if batch_index % 10 == 0:
                print(f"DINO spatial encoded {min(batch_index * 16, len(samples))}/{len(samples)}", flush=True)
    result = np.concatenate(features)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, signature=np.asarray(expected_signature), features=result)
    return result


def metrics(predicted: np.ndarray, targets: np.ndarray) -> dict[str, list[float]]:
    error = predicted - targets
    return {
        "mae": np.mean(np.abs(error), axis=0).tolist(),
        "mape": np.mean(np.abs(error) / np.maximum(targets, 1), axis=0).tolist(),
        "bias": np.mean(error, axis=0).tolist(),
    }


def candidates(seed: int):
    for alpha in [100.0, 300.0, 1000.0]:
        yield f"ridge_{alpha:g}", make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    for leaf in [3, 6, 10]:
        yield f"extra_trees_leaf_{leaf}", ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=leaf,
            max_features=0.6,
            n_jobs=2,
            random_state=seed,
        )
    for width in [128, 256]:
        yield f"mlp_{width}", make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(width,),
                alpha=3.0,
                learning_rate_init=5e-4,
                max_iter=600,
                early_stopping=True,
                validation_fraction=0.15,
                random_state=seed,
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=PROJECT / "data")
    parser.add_argument(
        "--cache",
        type=Path,
        default=PROJECT / "data" / "processed" / "cgmacros_dinov2_spatial_features.npz",
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--unlock-test", action="store_true")
    args = parser.parse_args()
    manifest = load_natural_manifest(args.data_root / "manifests" / "cgmacros.json")
    samples, bio, qa = load_samples(Path(manifest["extracted_path"]))
    assignments = participant_split(bio)
    split = np.asarray([assignments[sample.participant_id] for sample in samples])
    targets = np.asarray([sample.targets for sample in samples], dtype=np.float32)
    features = extract(
        samples,
        args.cache,
        signature(samples, manifest["sha256"]),
        args.workers,
        args.threads,
    )
    development = split == "development"
    calibration = split == "calibration"
    evaluated = []
    for name, model in candidates(17):
        model.fit(features[development], targets[development])
        predicted = np.maximum(model.predict(features[calibration]), 0)
        result = {"name": name, "calibration": metrics(predicted, targets[calibration]), "model": model}
        evaluated.append(result)
        print(json.dumps({"name": name, "calibration": result["calibration"]}), flush=True)
    selected = min(evaluated, key=lambda item: item["calibration"]["mae"][0])
    report = {
        "model": MODEL_ID,
        "feature_version": FEATURE_VERSION,
        "synthetic": False,
        "selection": {"name": selected["name"], "calibration": selected["calibration"]},
        "test_locked": not args.unlock_test,
        "data_qa": qa,
    }
    if args.unlock_test:
        test = split == "test"
        predicted = np.maximum(selected["model"].predict(features[test]), 0)
        report["test"] = metrics(predicted, targets[test])
        report["test_reused_after_prior_candidates"] = True
    output = PROJECT / "reports" / "nutrition_dinov2_spatial_benchmark.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
