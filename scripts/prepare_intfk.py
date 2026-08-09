"""Validate and index the natural In-TFK professional-image dataset."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from ritmagula.splitting import (  # noqa: E402
    assert_no_group_leakage,
    group_near_duplicate_hashes,
    perceptual_hash,
    stratified_group_split,
)


ARCHIVE = PROJECT / "data" / "raw" / "intfk_kaggle" / "traditional-food-knowledge-of-indonesia.zip"
EXTRACTED = PROJECT / "data" / "extracted" / "intfk_kaggle"
INDEX = PROJECT / "data" / "processed" / "intfk_professional_index.csv"
MANIFEST = PROJECT / "data" / "manifests" / "intfk_professional.json"
REPORT = PROJECT / "reports" / "intfk_data_qa.json"
EXPECTED_BYTES = 3_333_362_020
EXPECTED_SHA256 = "4bb3dd4c2625a415aef97c9faa008f15035f4975f4d53feef53b4bfd414f8d4a"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract_zip(archive_path: Path, target_dir: Path) -> None:
    """Extract a zip while rejecting traversal and symlink entries."""
    root = target_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = (target_dir / member.filename).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"unsafe In-TFK archive path: {member.filename}")
            unix_mode = (member.external_attr >> 16) & 0o170000
            if unix_mode == 0o120000:
                raise ValueError(f"In-TFK archive contains a symlink: {member.filename}")
        archive.extractall(target_dir)


def extract_archive_if_needed() -> None:
    """Extract the verified archive while rejecting traversal and symlink entries."""
    if (EXTRACTED / "food-tfk-images").is_dir():
        return
    safe_extract_zip(ARCHIVE, EXTRACTED)


def read_rows() -> list[dict[str, str]]:
    output = []
    for source_split in ["train", "dev", "test"]:
        path = EXTRACTED / f"{source_split}.csv"
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not {"Image Index", "Finding Labels"}.issubset(reader.fieldnames or []):
                raise ValueError(f"invalid In-TFK CSV schema: {path}")
            for row in reader:
                row["source_split"] = source_split
                output.append(row)
    return output


def capture_burst_proxies(rows: list[dict[str, str]]) -> list[str]:
    """Group consecutive camera filenames within a class as one capture burst.

    The paper describes 30--50 angles per food in one standardized mini studio.
    pHash catches almost identical frames, but a different angle of the same
    plated instance can have a distant hash. Filename bursts expose that weaker
    form of instance leakage without claiming unavailable session metadata.
    """
    numbered: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for index, row in enumerate(rows):
        match = re.search(r"IMG_(\d+)", row["Image Index"], flags=re.IGNORECASE)
        if match is None:
            raise ValueError(f"In-TFK image lacks capture sequence number: {row['Image Index']}")
        numbered[row["Finding Labels"]].append((int(match.group(1)), index))
    assignments = [""] * len(rows)
    for label, values in numbered.items():
        burst = 0
        previous: int | None = None
        for image_number, row_index in sorted(values):
            if previous is not None and image_number - previous > 2:
                burst += 1
            assignments[row_index] = f"{label}:burst-{burst}"
            previous = image_number
    return assignments


def main() -> None:
    if ARCHIVE.stat().st_size != EXPECTED_BYTES:
        raise ValueError("In-TFK archive byte count mismatch")
    archive_sha = sha256_file(ARCHIVE)
    if archive_sha != EXPECTED_SHA256:
        raise ValueError("In-TFK archive SHA-256 mismatch")
    extract_archive_if_needed()
    rows = read_rows()
    if len(rows) != 1643:
        raise ValueError(f"unexpected In-TFK labeled row count: {len(rows)}")
    names = [row["Image Index"] for row in rows]
    if len(set(names)) != len(names):
        raise ValueError("In-TFK image index is duplicated across source CSVs")
    image_root = EXTRACTED / "food-tfk-images"
    actual = {path.name for path in image_root.glob("*.jpg")}
    referenced = set(names)
    missing = sorted(referenced - actual)
    if missing:
        raise ValueError(f"In-TFK referenced images missing: {missing[:5]}")

    labels = sorted({row["Finding Labels"] for row in rows})
    if len(labels) != 34:
        raise ValueError(f"unexpected In-TFK active class count: {len(labels)}")
    one_hot_columns = [
        column
        for column in rows[0]
        if column not in {"Image Index", "Patient ID", "Finding Labels", "source_split"}
    ]
    invalid_one_hot = 0
    for row in rows:
        active = [column for column in one_hot_columns if row.get(column) == "1"]
        if active != [row["Finding Labels"]]:
            invalid_one_hot += 1
    if invalid_one_hot:
        raise ValueError(f"In-TFK one-hot labels inconsistent in {invalid_one_hot} rows")

    hashes = []
    corrupt = []
    resolutions = Counter()
    for index, row in enumerate(rows, start=1):
        path = image_root / row["Image Index"]
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                resolutions[f"{image.width}x{image.height}"] += 1
            hashes.append(perceptual_hash(path))
        except Exception as exc:  # pragma: no cover - real-data QA
            corrupt.append({"path": str(path), "error": type(exc).__name__})
        if index % 200 == 0:
            print(f"validated/phashed {index}/{len(rows)}", flush=True)
    if corrupt:
        raise ValueError(f"corrupt In-TFK images: {corrupt[:5]}")
    groups = group_near_duplicate_hashes(hashes, max_distance=4)
    group_labels: dict[int, set[str]] = defaultdict(set)
    group_source_splits: dict[int, set[str]] = defaultdict(set)
    for row, group in zip(rows, groups, strict=True):
        group_labels[group].add(row["Finding Labels"])
        group_source_splits[group].add(row["source_split"])
    cross_label_groups = [group for group, values in group_labels.items() if len(values) > 1]
    if cross_label_groups:
        raise ValueError(f"near-duplicate clusters cross labels: {cross_label_groups[:5]}")
    splits = stratified_group_split(
        [row["Finding Labels"] for row in rows],
        groups,
        calibration_fraction=0.15,
        test_fraction=0.15,
    )
    assert_no_group_leakage(groups, splits)
    capture_bursts = capture_burst_proxies(rows)
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    with INDEX.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "relative_path", "label", "domain", "source_split", "phash", "group",
                "capture_burst_proxy", "split",
            ],
        )
        writer.writeheader()
        for row, value, group, capture_burst, split in zip(
            rows, hashes, groups, capture_bursts, splits, strict=True
        ):
            writer.writerow(
                {
                    "relative_path": f"food-tfk-images/{row['Image Index']}",
                    "label": row["Finding Labels"],
                    "domain": "professional",
                    "source_split": row["source_split"],
                    "phash": f"{value:016x}",
                    "group": group,
                    "capture_burst_proxy": capture_burst,
                    "split": split,
                }
            )

    cross_source_groups = [group for group, values in group_source_splits.items() if len(values) > 1]
    split_counts = Counter(splits)
    burst_splits: dict[str, set[str]] = defaultdict(set)
    bursts_by_class: dict[str, set[str]] = defaultdict(set)
    for row, burst, split in zip(rows, capture_bursts, splits, strict=True):
        burst_splits[burst].add(split)
        bursts_by_class[row["Finding Labels"]].add(burst)
    cross_split_bursts = {
        burst for burst, assigned_splits in burst_splits.items() if len(assigned_splits) > 1
    }
    classes_with_fewer_than_three_bursts = sorted(
        label for label, bursts in bursts_by_class.items() if len(bursts) < 3
    )
    qa = {
        "labeled_images": len(rows),
        "active_classes": len(labels),
        "class_counts": Counter(row["Finding Labels"] for row in rows),
        "source_split_counts": Counter(row["source_split"] for row in rows),
        "reconstructed_group_split_counts": split_counts,
        "near_duplicate_groups": len(set(groups)),
        "near_duplicate_groups_with_multiple_images": sum(
            count > 1 for count in Counter(groups).values()
        ),
        "near_duplicate_samples": sum(
            count for count in Counter(groups).values() if count > 1
        ),
        "cross_source_split_groups": len(cross_source_groups),
        "cross_source_split_samples": sum(
            Counter(groups)[group] for group in cross_source_groups
        ),
        "cross_label_groups": 0,
        "capture_burst_proxy_definition": "same class and consecutive IMG number with gaps no greater than 2",
        "capture_burst_proxy_groups": len(set(capture_bursts)),
        "capture_burst_proxy_groups_crossing_reconstructed_splits": len(cross_split_bursts),
        "capture_burst_proxy_samples_crossing_reconstructed_splits": sum(
            burst in cross_split_bursts for burst in capture_bursts
        ),
        "classes_with_fewer_than_three_capture_bursts": classes_with_fewer_than_three_bursts,
        "independent_capture_burst_test_available": False,
        "recognition_test_independence_warning": (
            "The professional subset contains multi-angle studio bursts of the same plated instance. "
            "pHash groups do not prevent all burst-level leakage, and the 1,020-image smartphone "
            "domain-shift subset is unavailable in the public transport archive."
        ),
        "unreferenced_images": sorted(actual - referenced),
        "corrupt_images": 0,
        "resolution_count": len(resolutions),
        "top_resolutions": resolutions.most_common(10),
        "unused_one_hot_columns": [
            column for column in one_hot_columns if all(row.get(column) != "1" for row in rows)
        ],
    }
    manifest = {
        "schema_version": 2,
        "key": "intfk_professional",
        "title": "Traditional Food Knowledge of Indonesia (In-TFK professional images; Kaggle transport v3)",
        "version": "3",
        "url": "https://www.kaggle.com/datasets/arizbw/traditional-food-knowledge-of-indonesia",
        "resolved_url": "https://www.kaggle.com/datasets/arizbw/traditional-food-knowledge-of-indonesia?select=train.csv",
        "citation_url": "https://doi.org/10.1186/s40537-023-00728-1",
        "doi": "10.1186/s40537-023-00728-1",
        "license": "CC BY-SA 4.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "accessed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw_path": str(ARCHIVE.resolve()),
        "extracted_path": str(EXTRACTED.resolve()),
        "index_path": str(INDEX.resolve()),
        "bytes": ARCHIVE.stat().st_size,
        "sha256": archive_sha,
        "sample_count_on_disk": len(actual),
        "labeled_sample_count": len(rows),
        "expected_samples": 1644,
        "active_classes": labels,
        "synthetic": False,
        "commercial_use_allowed": True,
        "redistribution_allowed": True,
        "transport_warning": "Kaggle version 3 is a public transport copy; paper DOI identifies In-TFK.",
        "notes": (
            "Professional-camera subset only; smartphone domain-shift subset is not included in this archive. "
            "A pHash-held-out score is reported for audit but is not an independent deployment gate because "
            "sequential multi-angle capture bursts cross splits."
        ),
        "data_qa": qa,
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2, default=dict) + "\n", encoding="utf-8")
    REPORT.write_text(json.dumps(qa, indent=2, default=dict) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(MANIFEST), "index": str(INDEX), "qa": qa}, indent=2, default=dict))


if __name__ == "__main__":
    main()
