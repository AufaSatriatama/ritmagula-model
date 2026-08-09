"""Attach the source-backed MVP profile and candidate segmenter to the food artifact."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ARTIFACT = PROJECT / "artifacts" / "food"
MANIFEST = ARTIFACT / "manifest.json"
SOURCE_CATALOG = PROJECT / "src" / "ritmagula" / "data" / "mvp_food_profiles.json"
TARGET_CATALOG = ARTIFACT / "mvp_food_profiles.json"


def descriptor(path: Path) -> dict[str, object]:
    return {
        "path": path.relative_to(ARTIFACT).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    catalog = json.loads(SOURCE_CATALOG.read_text(encoding="utf-8"))
    if catalog.get("synthetic") is not False or catalog.get("clinical_use_allowed") is not False:
        raise RuntimeError("MVP catalog safety flags are invalid")
    if set(catalog["foods"]) != set(manifest["classes"]):
        raise RuntimeError("MVP catalog must cover every recognizer class exactly once")
    shutil.copyfile(SOURCE_CATALOG, TARGET_CATALOG)
    segmenter = PROJECT / "artifacts" / "food" / "experiments" / "segformer_b0.onnx"
    if not segmenter.is_file():
        raise RuntimeError("frozen experimental segmenter is missing")
    manifest.setdefault("files", {})["mvp_nutrition_catalog"] = descriptor(TARGET_CATALOG)
    manifest["files"]["mvp_segmenter"] = descriptor(segmenter)
    tkpi_manifest = str((PROJECT / "data" / "manifests" / "tkpi_2020.json").resolve())
    if tkpi_manifest not in manifest["dataset_manifests"]:
        manifest["dataset_manifests"].append(tkpi_manifest)
    manifest["mvp_assist"] = {
        "enabled": True,
        "mode": "candidate_then_user_confirmation",
        "requires_user_confirmation": True,
        "image_nutrition_suppressed": True,
        "strict_research_promotion_unchanged": True,
        "candidate_models_are_experimental": True,
        "catalog_version": catalog["catalog_version"],
        "catalog_food_count": len(catalog["foods"]),
        "model_versions": {
            "segmenter": "segformer-b0-uec-calibration-assist-1.0.0",
            "recognizer": f"{manifest['model_versions']['recognizer']}-experimental-assist",
            "nutrition": catalog["catalog_version"],
        },
        "safety_invariants": [
            "top-3 is a candidate list and may be wrong",
            "nutrition is created only after selected_label and portion are confirmed",
            "exact and analog TKPI mappings are disclosed in every confirmation response",
            "clinical_use_allowed remains false",
        ],
    }
    if any(bool(manifest["promotion"].get(name)) for name in ("segmenter", "recognizer", "nutrition")):
        raise RuntimeError("MVP packaging must not alter strict research promotion")
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(MANIFEST)


if __name__ == "__main__":
    main()
