from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def test_deep_fusion_artifact_is_deterministic_bounded_and_not_false_promoted() -> None:
    root = ROOT / "artifacts" / "risk_deep"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["synthetic"] is False
    assert manifest["clinical_use_allowed"] is False
    assert manifest["promoted_for_research_api"] is False
    assert manifest["release_gates"]["auroc_improvement_gte_0_01"] is True
    assert manifest["release_gates"]["brier_not_worse_by_0_01"] is False
    descriptor = manifest["files"]["ensemble"][0]
    path = root / descriptor["path"]
    assert _sha256(path) == descriptor["sha256"]
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    values = {
        "activity": np.zeros((2, 24), dtype=np.float32),
        "activity_mask": np.ones((2, 24), dtype=np.float32),
        "nutrition": np.zeros((2, 8), dtype=np.float32),
        "nutrition_mask": np.ones((2, 8), dtype=np.float32),
        "static": np.zeros((2, 5), dtype=np.float32),
        "static_mask": np.ones((2, 5), dtype=np.float32),
    }
    first = session.run(None, values)
    second = session.run(None, values)
    assert np.array_equal(first[0], second[0])
    assert np.all((first[0] >= 0) & (first[0] <= 1))
    assert np.allclose(first[0].sum(axis=1), 1, atol=1e-6)
    assert np.allclose(first[1].sum(axis=1), 1, atol=1e-6)

