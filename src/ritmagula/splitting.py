"""Leakage-safe grouping for perceptually near-duplicate food photographs."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from random import Random


def perceptual_hash(path: str | Path) -> int:
    import imagehash
    from PIL import Image

    with Image.open(path) as image:
        return int(str(imagehash.phash(image.convert("RGB"), hash_size=8)), 16)


def group_near_duplicate_hashes(hashes: list[int], max_distance: int = 4) -> list[int]:
    """Union 64-bit pHashes using four exact 16-bit LSH bands.

    Any pair at Hamming distance <=4 must share at least one exact band, so the
    candidate generation does not miss a qualifying pair.
    """
    parent = list(range(len(hashes)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, value in enumerate(hashes):
        for band in range(4):
            buckets[(band, (value >> (16 * band)) & 0xFFFF)].append(index)
    compared: set[tuple[int, int]] = set()
    for members in buckets.values():
        for position, left in enumerate(members):
            for right in members[position + 1 :]:
                pair = (min(left, right), max(left, right))
                if pair in compared:
                    continue
                compared.add(pair)
                if (hashes[left] ^ hashes[right]).bit_count() <= max_distance:
                    union(left, right)
    roots = [find(index) for index in range(len(hashes))]
    root_to_group = {root: group for group, root in enumerate(sorted(set(roots)))}
    return [root_to_group[root] for root in roots]


def stratified_group_split(
    labels: list[str],
    groups: list[int],
    *,
    calibration_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 20260803,
) -> list[str]:
    if len(labels) != len(groups):
        raise ValueError("label and group lengths differ")
    group_labels: dict[int, str] = {}
    for label, group in zip(labels, groups, strict=True):
        previous = group_labels.setdefault(group, label)
        if previous != label:
            raise ValueError("near-duplicate cluster crosses class labels; manual review required")
    by_label: dict[str, list[int]] = defaultdict(list)
    for group, label in group_labels.items():
        by_label[label].append(group)
    assignments: dict[int, str] = {}
    rng = Random(seed)
    for label_groups in by_label.values():
        rng.shuffle(label_groups)
        count = len(label_groups)
        test_count = max(1, round(count * test_fraction)) if count >= 3 else 0
        calibration_count = max(1, round(count * calibration_fraction)) if count >= 3 else 0
        for group in label_groups[:test_count]:
            assignments[group] = "test"
        for group in label_groups[test_count : test_count + calibration_count]:
            assignments[group] = "calibration"
        for group in label_groups[test_count + calibration_count :]:
            assignments[group] = "development"
    return [assignments[group] for group in groups]


def assert_no_group_leakage(groups: list[int], splits: list[str]) -> None:
    observed: dict[int, str] = {}
    for group, split in zip(groups, splits, strict=True):
        prior = observed.setdefault(group, split)
        if prior != split:
            raise ValueError(f"group {group} leaks across {prior} and {split}")
