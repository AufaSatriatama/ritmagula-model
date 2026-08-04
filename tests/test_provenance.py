from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from ritmagula.provenance import (
    MANIFEST_SCHEMA_VERSION,
    ProvenanceError,
    load_natural_manifest,
    safe_extract_archive,
    sha256_file,
)


def test_sha256_file(tmp_path: Path) -> None:
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"real observations")
    assert sha256_file(sample) == hashlib.sha256(b"real observations").hexdigest()


def test_synthetic_manifest_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.json"
    path.write_text(
        json.dumps({"schema_version": MANIFEST_SCHEMA_VERSION, "synthetic": True}),
        encoding="utf-8",
    )
    with pytest.raises(ProvenanceError, match="synthetic"):
        load_natural_manifest(path, verify_file=False)


def test_manifest_checksum_is_verified(tmp_path: Path) -> None:
    raw = tmp_path / "data.csv"
    raw.write_text("subject,value\n1,4\n", encoding="utf-8")
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "synthetic": False,
        "url": "https://example.org/data.csv",
        "version": "1",
        "license": "test-only fixture",
        "accessed_at_utc": "2026-08-03T00:00:00+00:00",
        "sha256": sha256_file(raw),
        "sample_count_on_disk": 1,
        "raw_path": str(raw),
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert load_natural_manifest(path)["sha256"] == manifest["sha256"]
    raw.write_text("changed", encoding="utf-8")
    with pytest.raises(ProvenanceError, match="checksum changed"):
        load_natural_manifest(path)


def test_zip_slip_is_blocked(tmp_path: Path) -> None:
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../outside.txt", "blocked")
    with pytest.raises(ProvenanceError, match="escapes destination"):
        safe_extract_archive(archive, tmp_path / "output")
