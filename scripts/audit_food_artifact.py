"""Evaluate the frozen food recognizer artifact and profile ONNX CPU inference."""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT))

from ritmagula.calibration import expected_calibration_error, softmax  # noqa: E402
from ritmagula.provenance import load_natural_manifest  # noqa: E402
from scripts.train_food_recognition import build_splits, scan_intfk  # noqa: E402


def preprocess(path: Path, config: dict[str, object]) -> np.ndarray:
    height, width = config["size"]
    with Image.open(path) as source:
        image = source.convert("RGB")
        resize_shorter = config.get("resize_shorter")
        if resize_shorter:
            scale = float(resize_shorter) / min(image.size)
            image = image.resize(
                (round(image.width * scale), round(image.height * scale)),
                Image.Resampling.BILINEAR,
            )
            left = max((image.width - width) // 2, 0)
            top = max((image.height - height) // 2, 0)
            image = image.crop((left, top, left + width, top + height))
        else:
            image = image.resize((width, height), Image.Resampling.BILINEAR)
    values = np.asarray(image, dtype=np.float32) / 255.0
    values = (values - np.asarray(config["mean"], dtype=np.float32)) / np.asarray(config["std"], dtype=np.float32)
    return np.transpose(values, (2, 0, 1)).astype(np.float32)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import onnxruntime as ort
    import psutil
    import seaborn as sns
    from sklearn.metrics import confusion_matrix, f1_score

    artifact_dir = PROJECT / "artifacts" / "food"
    manifest = json.loads((artifact_dir / "manifest.json").read_text(encoding="utf-8"))
    descriptor = manifest["files"].get("recognizer")
    if not descriptor:
        raise SystemExit("recognizer artifact unavailable")
    source_manifest = load_natural_manifest(manifest["dataset_manifests"][0])
    samples = scan_intfk(Path(source_manifest["extracted_path"]), "audit")
    splits, data_qa = build_splits(samples, False)
    test_samples = [sample for sample, split in zip(samples, splits, strict=True) if split == "test"]
    classes = manifest["classes"]
    class_to_index = {name: index for index, name in enumerate(classes)}
    labels = np.asarray([class_to_index[sample.label] for sample in test_samples], dtype=int)
    config = manifest["preprocessing"]["recognizer"]
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(artifact_dir / descriptor["path"]), sess_options=session_options, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    logits = []
    for start in range(0, len(test_samples), 32):
        batch = np.stack([preprocess(sample.path, config) for sample in test_samples[start:start + 32]])
        logits.append(session.run(None, {input_name: batch})[0])
    logits = np.concatenate(logits)
    temperature = float(manifest["calibration"]["recognition_temperature"])
    probability = softmax(logits / temperature, axis=1)
    predicted = np.argmax(probability, axis=1)
    top3 = np.argsort(probability, axis=1)[:, -3:]
    metrics = {
        "n_test": len(labels),
        "macro_f1": float(f1_score(labels, predicted, average="macro")),
        "top1_accuracy": float(np.mean(predicted == labels)),
        "top3_accuracy": float(np.mean([label in row for label, row in zip(labels, top3, strict=True)])),
        "ece": float(expected_calibration_error(probability, labels)),
    }

    figure_dir = PROJECT / "reports" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(labels, predicted)
    plt.figure(figsize=(8.2, 7.0))
    sns.heatmap(matrix, cmap="Blues", annot=True, fmt="d", xticklabels=classes, yticklabels=classes, cbar=False)
    plt.xlabel("Predicted")
    plt.ylabel("Observed")
    plt.title("Indonesian-food recognition — pHash-grouped test")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(figure_dir / "food_recognition_confusion.png", dpi=180)
    plt.close()

    confidence = np.max(probability, axis=1)
    correct = predicted == labels
    observed, expected = [], []
    edges = np.linspace(0, 1, 11)
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        members = (confidence > lower) & (confidence <= upper)
        if np.any(members):
            expected.append(float(np.mean(confidence[members])))
            observed.append(float(np.mean(correct[members])))
    plt.figure(figsize=(5.5, 4.5))
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.plot(expected, observed, marker="o", color="#0C7C86")
    plt.xlabel("Mean confidence")
    plt.ylabel("Observed accuracy")
    plt.title("Recognition reliability")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(figure_dir / "food_recognition_reliability.png", dpi=180)
    plt.close()

    warm = np.stack([preprocess(sample.path, config) for sample in test_samples[:30]])
    for item in warm[:3]:
        session.run(None, {input_name: item[None, ...]})
    process = psutil.Process(os.getpid())
    rss_before = process.memory_info().rss
    timings = []
    for item in warm:
        started = time.perf_counter()
        session.run(None, {input_name: item[None, ...]})
        timings.append((time.perf_counter() - started) * 1000)
    rss_after = process.memory_info().rss
    timings.sort()
    artifact_bytes = sum(path.stat().st_size for path in artifact_dir.glob("*.onnx"))
    report = {
        "metrics_recomputed": metrics,
        "data_qa": data_qa,
        "latency_ms_onnx_cpu_4_threads": {
            "component": "experimental_recognizer_only",
            "runs": len(timings),
            "median": statistics.median(timings),
            "p95": float(np.quantile(timings, 0.95)),
            "target_p95_lte_3000": float(np.quantile(timings, 0.95)) <= 3000,
        },
        "full_food_pipeline_latency_assessable": False,
        "full_food_pipeline_latency_reason": "segmenter/recognizer/nutrition combination is not promoted",
        "memory_rss_bytes": {"before": rss_before, "after": rss_after, "drift": rss_after - rss_before},
        "artifact_onnx_bytes": artifact_bytes,
        "weight_gate_lte_512mb": artifact_bytes <= 512 * 1024 * 1024,
        "figures": ["food_recognition_confusion.png", "food_recognition_reliability.png"],
    }
    (PROJECT / "reports" / "food_deployment.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
