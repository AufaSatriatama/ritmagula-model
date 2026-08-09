from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from ritmagula.release_control import (
    ReleaseControlError,
    activate_release,
    rollback_release,
    resolve_active_release,
)


def _artifact(root: Path, name: str, promoted: bool) -> Path:
    target = root / name
    target.mkdir()
    model = target / "model.onnx"
    model.write_bytes(f"natural-model-{name}".encode())
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    manifest = {
        "schema_version": 2,
        "synthetic": False,
        "clinical_use_allowed": False,
        "promoted_for_research_api": promoted,
        "model_versions": {"risk": name},
        "files": {
            "ensemble": [
                {"path": model.name, "bytes": model.stat().st_size, "sha256": digest}
            ]
        },
    }
    (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return target


def _food_artifact(root: Path, name: str, promotion: dict[str, bool]) -> Path:
    target = root / name
    target.mkdir()
    model = target / "model.onnx"
    model.write_bytes(f"natural-food-model-{name}".encode())
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    manifest = {
        "schema_version": 2,
        "synthetic": False,
        "clinical_use_allowed": False,
        "promotion": promotion,
        "model_versions": {component: name for component in promotion},
        "files": {"segmenter": {"path": model.name, "bytes": model.stat().st_size, "sha256": digest}},
    }
    (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return target


def _food_mvp_artifact(root: Path, name: str) -> Path:
    target = _food_artifact(
        root,
        name,
        {"segmenter": False, "recognizer": False, "nutrition": False},
    )
    manifest_path = target / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_descriptor = manifest["files"].pop("segmenter")
    catalog = target / "mvp_food_profiles.json"
    catalog.write_text('{"synthetic":false}', encoding="utf-8")
    catalog_digest = hashlib.sha256(catalog.read_bytes()).hexdigest()
    manifest["files"] = {
        "recognizer": model_descriptor,
        "mvp_nutrition_catalog": {
            "path": catalog.name,
            "bytes": catalog.stat().st_size,
            "sha256": catalog_digest,
        },
    }
    manifest["mvp_assist"] = {
        "enabled": True,
        "requires_user_confirmation": True,
        "image_nutrition_suppressed": True,
        "model_versions": {
            "recognizer": f"{name}-assist",
            "nutrition": "tkpi-assist-test",
        },
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return target


def test_activation_requires_gate_or_explicit_research_fallback_and_can_rollback(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    fallback = _artifact(artifacts, "fallback", False)
    promoted = _artifact(artifacts, "promoted", True)
    registry = artifacts / "registry.json"
    with pytest.raises(ReleaseControlError, match="gates"):
        activate_release(registry, artifacts, "risk", fallback)
    first = activate_release(
        registry,
        artifacts,
        "risk",
        fallback,
        allow_unpromoted_research=True,
    )
    assert first["mode"] == "research_fallback"
    second = activate_release(registry, artifacts, "risk", promoted)
    assert second["mode"] == "promoted"
    assert resolve_active_release(registry, artifacts, "risk") == promoted.resolve()
    rolled_back = rollback_release(registry, artifacts, "risk")
    assert rolled_back["artifact"] == "fallback"
    assert rolled_back["rollback"] is True


def test_activation_detects_corrupted_artifact(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    candidate = _artifact(artifacts, "candidate", True)
    (candidate / "model.onnx").write_bytes(b"corrupt")
    with pytest.raises(ReleaseControlError, match="size mismatch|checksum mismatch"):
        activate_release(artifacts / "registry.json", artifacts, "risk", candidate)


def test_food_segmenter_can_activate_as_safe_partial_but_nutrition_alone_cannot(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    segmenter = _food_artifact(
        artifacts,
        "segmenter-only",
        {"segmenter": True, "recognizer": False, "nutrition": False},
    )
    nutrition = _food_artifact(
        artifacts,
        "nutrition-only",
        {"segmenter": False, "recognizer": False, "nutrition": True},
    )
    registry = artifacts / "registry.json"
    activated = activate_release(registry, artifacts, "food", segmenter)
    assert activated["mode"] == "promoted_partial"
    assert activated["component_promotion"]["segmenter"] is True
    assert activated["model_versions"] == {
        "segmenter": "segmenter-only",
        "recognizer": "not_promoted",
        "nutrition": "not_promoted",
    }
    with pytest.raises(ReleaseControlError, match="gates"):
        activate_release(registry, artifacts, "food", nutrition)


def test_food_mvp_assist_can_activate_without_changing_strict_promotion(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    candidate = _food_mvp_artifact(artifacts, "food-mvp")
    entry = activate_release(artifacts / "registry.json", artifacts, "food", candidate)
    assert entry["mode"] == "mvp_assist"
    assert entry["assistive_use"] is True
    assert not any(entry["component_promotion"].values())
    assert entry["model_versions"]["nutrition"] == "tkpi-assist-test"
