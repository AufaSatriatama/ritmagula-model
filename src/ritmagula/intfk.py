"""Audited In-TFK index loading for recognition training."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PreparedInTFKSample:
    path: Path
    label: str
    domain: str


def load_prepared_intfk(
    manifest: dict[str, Any],
) -> tuple[list[PreparedInTFKSample], list[str], dict[str, Any]]:
    """Load an audited flat archive while preserving its locked pHash split."""
    root = Path(manifest["extracted_path"]).resolve()
    index_path = Path(manifest["index_path"]).resolve()
    samples: list[PreparedInTFKSample] = []
    splits: list[str] = []
    allowed_splits = {"development", "calibration", "test"}
    with index_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"relative_path", "label", "domain", "split"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"prepared In-TFK index lacks columns: {sorted(required)}")
        for row in reader:
            path = (root / row["relative_path"]).resolve()
            if root not in path.parents or not path.is_file():
                raise ValueError(f"invalid prepared In-TFK image path: {path}")
            split = row["split"]
            if split not in allowed_splits:
                raise ValueError(f"invalid prepared In-TFK split: {split}")
            samples.append(PreparedInTFKSample(path, row["label"], row["domain"]))
            splits.append(split)
    expected = int(manifest.get("labeled_sample_count", 0))
    if not samples or (expected and len(samples) != expected):
        raise ValueError(f"prepared In-TFK sample count mismatch: {len(samples)} != {expected}")
    qa = dict(manifest.get("data_qa", {}))
    qa["split_source"] = "prepared pHash-grouped index"
    qa["cross_label_groups_excluded"] = int(qa.get("cross_label_groups", 0))
    qa["cross_label_samples_excluded"] = 0
    return samples, splits, qa
