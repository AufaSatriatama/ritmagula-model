from __future__ import annotations

import pytest

from ritmagula.splitting import assert_no_group_leakage, group_near_duplicate_hashes, stratified_group_split


def test_near_duplicates_share_group() -> None:
    base = 0x1234567890ABCDEF
    hashes = [base, base ^ 0b1011, 0xFFFFFFFFFFFFFFFF]
    groups = group_near_duplicate_hashes(hashes, max_distance=4)
    assert groups[0] == groups[1]
    assert groups[2] != groups[0]


def test_group_split_has_no_leakage() -> None:
    labels = ["a"] * 6 + ["b"] * 6
    groups = list(range(12))
    splits = stratified_group_split(labels, groups)
    assert set(splits) == {"development", "calibration", "test"}
    assert_no_group_leakage(groups, splits)


def test_cross_label_duplicate_requires_review() -> None:
    with pytest.raises(ValueError, match="crosses class labels"):
        stratified_group_split(["a", "b"], [1, 1])
