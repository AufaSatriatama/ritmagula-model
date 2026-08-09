from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from ritmagula.intfk import load_prepared_intfk
from scripts.prepare_intfk import safe_extract_zip


ROOT = Path(__file__).resolve().parents[1]


def test_prepared_intfk_preserves_locked_split(tmp_path: Path) -> None:
    root = tmp_path / "images"
    root.mkdir()
    (root / "a.jpg").write_bytes(b"image-a")
    (root / "b.jpg").write_bytes(b"image-b")
    index = tmp_path / "index.csv"
    index.write_text(
        "relative_path,label,domain,split\n"
        "a.jpg,gado-gado,professional,development\n"
        "b.jpg,rawon,professional,test\n",
        encoding="utf-8",
    )
    samples, splits, qa = load_prepared_intfk(
        {
            "extracted_path": str(root),
            "index_path": str(index),
            "labeled_sample_count": 2,
            "data_qa": {"cross_label_groups": 0},
        }
    )
    assert [sample.label for sample in samples] == ["gado-gado", "rawon"]
    assert splits == ["development", "test"]
    assert qa["split_source"] == "prepared pHash-grouped index"


def test_prepared_intfk_rejects_path_escape(tmp_path: Path) -> None:
    root = tmp_path / "images"
    root.mkdir()
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"image")
    index = tmp_path / "index.csv"
    index.write_text(
        "relative_path,label,domain,split\n../outside.jpg,gado-gado,professional,test\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid prepared In-TFK image path"):
        load_prepared_intfk(
            {"extracted_path": str(root), "index_path": str(index), "labeled_sample_count": 1}
        )


def test_intfk_safe_extract_rejects_archive_path_escape(tmp_path: Path) -> None:
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("../outside.txt", "escape")
    with pytest.raises(ValueError, match="unsafe In-TFK archive path"):
        safe_extract_zip(archive, tmp_path / "extract")
    assert not (tmp_path / "outside.txt").exists()


def test_nonindependent_capture_bursts_block_recognizer_promotion() -> None:
    qa = json.loads((ROOT / "reports" / "intfk_data_qa.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "artifacts" / "food" / "manifest.json").read_text(encoding="utf-8"))
    assert qa["independent_capture_burst_test_available"] is False
    assert qa["capture_burst_proxy_groups_crossing_reconstructed_splits"] > 0
    assert manifest["evaluation"]["release_gates"]["independent_capture_or_domain_shift_test"] is False
    assert manifest["evaluation"]["external_recognition_audit"]["known_coarse"]["macro_f1"] < 0.75
    assert manifest["promotion"]["recognizer"] is False
