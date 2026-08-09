"""Cross-source audit of the In-TFK recognizer on natural Indonesian food images.

This does not replace the missing 34-class smartphone set. It tests overlapping
coarse labels and unknown-food abstention on the independently sourced Mendeley
dataset after cross-dataset pHash de-duplication.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from ritmagula.calibration import softmax  # noqa: E402
from ritmagula.provenance import load_natural_manifest  # noqa: E402
from ritmagula.splitting import perceptual_hash  # noqa: E402


KNOWN_GROUPS = {
    "gado_gado": ["gado-gado"],
    "gudeg": ["gudeg"],
    "pempek": ["pempek-palembang"],
    "rawon": ["rawon-surabaya"],
    "rendang": ["rendang"],
    "sate": ["sate-ayam-madura", "sate-lilit", "sate-maranggi"],
    "soto": ["soto-ayam-lamongan", "soto-banjar"],
}
UNKNOWN_CLASSES = {"bakso", "bebek_betutu", "nasi_goreng"}


def infer_label(path: Path, root: Path) -> str:
    for parent in path.parents:
        if parent == root.parent:
            break
        normalized = parent.name.strip().lower().replace(" ", "_")
        if normalized and normalized not in {"images", "image", "dataset", "data"}:
            return normalized
    raise ValueError(f"cannot infer label: {path}")


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def transform(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as source:
        image = source.convert("RGB")
    shorter = round(size * 1.085)
    width, height = image.size
    scale = shorter / min(width, height)
    image = image.resize((round(width * scale), round(height * scale)), Image.Resampling.BILINEAR)
    left = (image.width - size) // 2
    top = (image.height - size) // 2
    image = image.crop((left, top, left + size, top + size))
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.asarray([0.485, 0.456, 0.406])) / np.asarray([0.229, 0.224, 0.225])
    return array.transpose(2, 0, 1).astype(np.float32)


def main() -> None:
    import csv
    import onnxruntime as ort

    food_manifest = json.loads((PROJECT / "artifacts" / "food" / "manifest.json").read_text(encoding="utf-8"))
    intfk_manifest = load_natural_manifest(PROJECT / "data" / "manifests" / "intfk_professional.json")
    external_manifest = load_natural_manifest(PROJECT / "data" / "manifests" / "indonesian_food_mendeley.json")
    classes = food_manifest["classes"]
    class_index = {label: index for index, label in enumerate(classes)}
    if not all(label in class_index for labels in KNOWN_GROUPS.values() for label in labels):
        raise ValueError("recognizer class mapping does not match external audit")
    with Path(intfk_manifest["index_path"]).open(encoding="utf-8") as handle:
        intfk_hashes = [int(row["phash"], 16) for row in csv.DictReader(handle)]
    external_root = Path(external_manifest["extracted_path"])
    candidates = []
    excluded_near_duplicate = 0
    cache_path = PROJECT / "data" / "processed" / "mendeley_external_phashes.json"
    if cache_path.is_file():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        cache = {}
    for index, path in enumerate(sorted(external_root.rglob("*")), start=1):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        relative = path.relative_to(external_root).as_posix()
        value = int(cache[relative], 16) if relative in cache else perceptual_hash(path)
        cache[relative] = f"{value:016x}"
        if any(hamming(value, other) <= 4 for other in intfk_hashes):
            excluded_near_duplicate += 1
            continue
        label = infer_label(path, external_root)
        if label in KNOWN_GROUPS or label in UNKNOWN_CLASSES:
            candidates.append((path, label))
        if index % 1000 == 0:
            print(f"hashed {index} external files", flush=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, sort_keys=True) + "\n", encoding="utf-8")
    # Fixed cap keeps the audit reproducible and avoids allowing large classes to
    # dominate. Sampling is by sorted path, never by model result.
    selected = []
    counts = Counter()
    for path, label in candidates:
        if counts[label] < 100:
            selected.append((path, label))
            counts[label] += 1
    model_path = PROJECT / "artifacts" / "food" / food_manifest["files"]["recognizer"]["path"]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
    size = int(food_manifest["preprocessing"]["recognizer"]["size"][0])
    logits = []
    batch_size = 16
    for start in range(0, len(selected), batch_size):
        images = np.stack([transform(path, size) for path, _ in selected[start : start + batch_size]])
        logits.append(session.run(None, {session.get_inputs()[0].name: images})[0])
    probability = softmax(np.concatenate(logits) / food_manifest["calibration"]["recognition_temperature"], axis=1)
    predicted_index = np.argmax(probability, axis=1)
    predicted_fine = [classes[index] for index in predicted_index]
    fine_to_coarse = {
        fine: coarse for coarse, fine_labels in KNOWN_GROUPS.items() for fine in fine_labels
    }
    known_mask = np.asarray([label in KNOWN_GROUPS for _, label in selected])
    known_truth = [label for _, label in selected if label in KNOWN_GROUPS]
    known_prediction = [
        fine_to_coarse.get(predicted, "other")
        for predicted, keep in zip(predicted_fine, known_mask, strict=True)
        if keep
    ]
    max_probability = probability.max(axis=1)
    entropy = -np.sum(probability * np.log(np.clip(probability, 1e-12, 1)), axis=1)
    unknown_predicted = (
        (max_probability < food_manifest["calibration"]["unknown_probability_threshold"])
        | (entropy > food_manifest["calibration"]["unknown_entropy_threshold"])
    )
    unknown_truth = ~known_mask
    report = {
        "synthetic": False,
        "dataset_manifest": str((PROJECT / "data" / "manifests" / "indonesian_food_mendeley.json").resolve()),
        "scope": "seven overlapping coarse labels plus three unknown classes; not a 34-class replacement",
        "sample_counts": dict(counts),
        "cross_dataset_phash_threshold": 4,
        "cross_dataset_near_duplicates_excluded": excluded_near_duplicate,
        "known_coarse": {
            "n": len(known_truth),
            "accuracy": float(accuracy_score(known_truth, known_prediction)),
            "macro_f1": float(f1_score(known_truth, known_prediction, average="macro")),
        },
        "unknown_detection": {
            "n_unknown": int(unknown_truth.sum()),
            "recall": float(np.mean(unknown_predicted[unknown_truth])),
            "known_acceptance_rate": float(np.mean(~unknown_predicted[known_mask])),
        },
        "limitations": [
            "The external dataset originated from reviewed web-search images and can contain label noise.",
            "Only seven coarse In-TFK label groups overlap; the missing smartphone subset is still required for promotion.",
        ],
    }
    target = PROJECT / "reports" / "food_recognition_external_audit.json"
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    # Make the deployment decision machine-readable. A good internal score must
    # never survive activation when the cross-source audit shows domain failure.
    external_manifest_path = str(
        (PROJECT / "data" / "manifests" / "indonesian_food_mendeley.json").resolve()
    )
    food_manifest["dataset_manifests"] = list(
        dict.fromkeys(food_manifest.get("dataset_manifests", []) + [external_manifest_path])
    )
    food_manifest.setdefault("evaluation", {})["external_recognition_audit"] = report
    food_manifest["promotion"]["recognizer"] = False
    food_manifest["promotion"]["research_api_fallback"] = "service_not_ready_no_promoted_food_component"
    (PROJECT / "artifacts" / "food" / "manifest.json").write_text(
        json.dumps(food_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
