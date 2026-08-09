"""Checksum-gated model activation registry with recoverable rollback history."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ReleaseControlError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _descriptors(value: Any):
    if isinstance(value, dict):
        if {"path", "sha256"}.issubset(value):
            yield value
        else:
            for nested in value.values():
                yield from _descriptors(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _descriptors(nested)


def verify_artifact(artifact_dir: str | Path, service: str) -> dict[str, Any]:
    root = Path(artifact_dir).resolve()
    try:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReleaseControlError("cannot read artifact manifest") from exc
    if manifest.get("schema_version") != 2 or manifest.get("synthetic") is not False:
        raise ReleaseControlError("artifact schema/provenance is not eligible")
    if manifest.get("clinical_use_allowed") is not False:
        raise ReleaseControlError("clinical-use artifacts are outside this research registry")
    found = 0
    for descriptor in _descriptors(manifest.get("files", {})):
        path = (root / descriptor["path"]).resolve()
        if root not in path.parents or not path.is_file():
            raise ReleaseControlError("artifact descriptor escapes root or is missing")
        if path.stat().st_size != int(descriptor.get("bytes", path.stat().st_size)):
            raise ReleaseControlError(f"artifact size mismatch: {path.name}")
        if _sha256(path) != descriptor["sha256"]:
            raise ReleaseControlError(f"artifact checksum mismatch: {path.name}")
        found += 1
    if found == 0:
        raise ReleaseControlError("artifact contains no model files")
    if service == "food":
        promotion = manifest.get("promotion", {})
        component_promotion = {
            name: bool(promotion.get(name))
            for name in ["segmenter", "recognizer", "nutrition"]
        }
        # A promoted segmenter or recognizer can safely provide a partial response.
        # Nutrition alone is never eligible because it lacks food-presence evidence.
        promoted = component_promotion["segmenter"] or component_promotion["recognizer"]
        mvp = manifest.get("mvp_assist", {})
        assistive = bool(
            mvp.get("enabled")
            and mvp.get("requires_user_confirmation")
            and mvp.get("image_nutrition_suppressed")
            and manifest.get("files", {}).get("recognizer")
            and manifest.get("files", {}).get("mvp_nutrition_catalog")
        )
    elif service == "risk":
        component_promotion = None
        promoted = bool(manifest.get("promoted_for_research_api", False))
        assistive = False
    else:
        raise ReleaseControlError("service must be risk or food")
    return {
        "manifest": manifest,
        "promoted": promoted,
        "assistive": assistive,
        "component_promotion": component_promotion,
        "root": root,
        "files_verified": found,
    }


def _read_registry(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"schema_version": 1, "active": {}, "history": []}
    try:
        registry = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReleaseControlError("cannot read release registry") from exc
    if registry.get("schema_version") != 1:
        raise ReleaseControlError("unsupported release registry schema")
    return registry


def _atomic_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def activate_release(
    registry_path: str | Path,
    artifacts_root: str | Path,
    service: str,
    artifact_dir: str | Path,
    *,
    allow_unpromoted_research: bool = False,
) -> dict[str, Any]:
    registry_file = Path(registry_path).resolve()
    artifacts = Path(artifacts_root).resolve()
    verification = verify_artifact(artifact_dir, service)
    root: Path = verification["root"]
    if root != artifacts and artifacts not in root.parents:
        raise ReleaseControlError("artifact must stay inside the configured artifacts root")
    if not verification["promoted"] and not verification["assistive"] and not allow_unpromoted_research:
        raise ReleaseControlError("artifact release gates have not passed")
    if verification["assistive"] and not verification["promoted"]:
        mode = "mvp_assist"
    elif verification["promoted"] and service == "food" and not all(
        verification["component_promotion"].values()
    ):
        mode = "promoted_partial"
    else:
        mode = "promoted" if verification["promoted"] else "research_fallback"
    relative = root.relative_to(artifacts).as_posix()
    versions = dict(verification["manifest"].get("model_versions", {}))
    if service == "food" and mode == "mvp_assist":
        versions = dict(verification["manifest"]["mvp_assist"].get("model_versions", {}))
    elif service == "food" and verification["component_promotion"] is not None:
        versions = {
            component: str(versions.get(component, "unavailable"))
            if enabled
            else "not_promoted"
            for component, enabled in verification["component_promotion"].items()
        }
    entry = {
        "service": service,
        "artifact": relative,
        "mode": mode,
        "activated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_versions": versions,
        "files_verified": verification["files_verified"],
    }
    if verification["component_promotion"] is not None:
        entry["component_promotion"] = verification["component_promotion"]
    if verification["assistive"]:
        entry["assistive_use"] = True
    registry = _read_registry(registry_file)
    registry["active"][service] = entry
    registry["history"].append(entry)
    registry["history"] = registry["history"][-50:]
    _atomic_write(registry_file, registry)
    return entry


def rollback_release(registry_path: str | Path, artifacts_root: str | Path, service: str) -> dict[str, Any]:
    registry_file = Path(registry_path).resolve()
    artifacts = Path(artifacts_root).resolve()
    registry = _read_registry(registry_file)
    current = registry.get("active", {}).get(service)
    if current is None:
        raise ReleaseControlError("service has no active release")
    candidates = [
        item
        for item in reversed(registry.get("history", [])[:-1])
        if item.get("service") == service and item.get("artifact") != current.get("artifact")
    ]
    if not candidates:
        raise ReleaseControlError("no previous distinct release is available")
    previous = candidates[0]
    target = (artifacts / previous["artifact"]).resolve()
    verification = verify_artifact(target, service)
    if artifacts not in target.parents:
        raise ReleaseControlError("rollback target escapes artifacts root")
    entry = {
        **previous,
        "activated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rollback": True,
        "files_verified": verification["files_verified"],
    }
    registry["active"][service] = entry
    registry["history"].append(entry)
    registry["history"] = registry["history"][-50:]
    _atomic_write(registry_file, registry)
    return entry


def resolve_active_release(registry_path: str | Path, artifacts_root: str | Path, service: str) -> Path:
    registry = _read_registry(Path(registry_path).resolve())
    active = registry.get("active", {}).get(service)
    if active is None:
        raise ReleaseControlError(f"no active {service} release")
    artifacts = Path(artifacts_root).resolve()
    target = (artifacts / active["artifact"]).resolve()
    if artifacts not in target.parents:
        raise ReleaseControlError("active release escapes artifacts root")
    verify_artifact(target, service)
    return target
