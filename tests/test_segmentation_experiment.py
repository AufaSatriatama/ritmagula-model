from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


ROOT = Path(__file__).resolve().parents[1]


def test_full_segmenter_artifact_is_gated_and_deterministic() -> None:
    report = json.loads((ROOT / "reports" / "food_segmentation_metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "artifacts" / "food" / "manifest.json").read_text(encoding="utf-8"))
    assert report["resource_limited"] is False
    assert report["sample_counts"]["development"] >= 7_500
    assert report["sample_counts"]["calibration"] >= 1_300
    assert report["release_gates"]["full_dataset_evaluation"] is True
    if report["release_gates"]["official_test_unlocked"]:
        assert report["sample_counts"]["test"] == 1_000
        assert report["test_metrics"] is not None
        expected_promotion = all(report["release_gates"].values())
        assert manifest["promotion"]["segmenter"] is expected_promotion
    else:
        assert report["test_metrics"] is None
        assert manifest["promotion"]["segmenter"] is False
    assert report["onnx_parity_max_abs"] <= 1e-4

    descriptor = report["artifact"]
    model = ROOT / "artifacts" / "food" / descriptor["path"]
    assert model.stat().st_size == descriptor["bytes"]
    assert hashlib.sha256(model.read_bytes()).hexdigest() == descriptor["sha256"]
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    _, _, height, width = session.get_inputs()[0].shape
    image = np.zeros((1, 3, height, width), dtype=np.float32)
    first = session.run(["logits"], {"image": image})[0]
    second = session.run(["logits"], {"image": image})[0]
    assert first.shape[0] == 1 and first.shape[1] == 103
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, second)
