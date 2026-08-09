"""Dataset provenance and integrity utilities.

The training pipeline accepts only manifests produced by this module. A manifest
explicitly marked as synthetic is rejected before any sample is loaded.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


MANIFEST_SCHEMA_VERSION = 2


class ProvenanceError(RuntimeError):
    """Raised when provenance is missing, unsafe, or inconsistent."""


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    title: str
    version: str
    url: str
    filename: str
    license: str
    license_url: str
    citation_url: str
    doi: str | None = None
    expected_sha256: str | None = None
    expected_samples: int | None = None
    extract: bool = False
    redistribution_allowed: bool = False
    synthetic: bool = False
    notes: str = ""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def aggregate_file_descriptors(descriptors: Iterable[dict[str, Any]]) -> str:
    """Hash an ordered set of file identities without concatenating large files."""
    normalized = []
    for descriptor in descriptors:
        path = Path(descriptor["path"])
        normalized.append(
            f"{path.name}:{descriptor['bytes']}:{str(descriptor['sha256']).lower()}"
        )
    return hashlib.sha256("\n".join(sorted(normalized)).encode("utf-8")).hexdigest()


def _safe_member_path(destination: Path, member_name: str) -> Path:
    target = (destination / member_name).resolve()
    destination = destination.resolve()
    if target != destination and destination not in target.parents:
        raise ProvenanceError(f"archive member escapes destination: {member_name}")
    return target


def safe_extract_archive(archive: str | Path, destination: str | Path) -> None:
    archive_path = Path(archive)
    output = Path(destination)
    output.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as bundle:
            for member in bundle.infolist():
                _safe_member_path(output, member.filename)
            bundle.extractall(output)
        return
    if tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path) as bundle:
            for member in bundle.getmembers():
                _safe_member_path(output, member.name)
                if member.issym() or member.islnk():
                    raise ProvenanceError("symbolic and hard links are not accepted in dataset archives")
            bundle.extractall(output, filter="data")
        return
    raise ProvenanceError(f"unsupported archive: {archive_path.name}")


def _download_atomic(url: str, destination: Path, timeout_seconds: int = 120) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "RitmaGula-research-downloader/2.0"},
    )
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=destination.name + ".",
            suffix=".partial",
            dir=destination.parent,
            delete=False,
        ) as temp:
            temp_path = Path(temp.name)
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                final_url = response.geturl()
                content_type = response.headers.get("Content-Type")
                shutil.copyfileobj(response, temp, length=8 * 1024 * 1024)
            temp.flush()
            os.fsync(temp.fileno())
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
    assert temp_path is not None
    temp_path.replace(destination)
    return {"resolved_url": final_url, "content_type": content_type}


def count_samples(root: str | Path) -> int:
    sample_suffixes = {".jpg", ".jpeg", ".png", ".csv", ".xpt", ".parquet"}
    return sum(
        1
        for item in Path(root).rglob("*")
        if item.is_file() and item.suffix.lower() in sample_suffixes
    )


def download_dataset(
    spec: DatasetSpec,
    raw_root: str | Path,
    extracted_root: str | Path,
    manifest_root: str | Path,
    *,
    force: bool = False,
) -> dict[str, Any]:
    if spec.synthetic:
        raise ProvenanceError(f"dataset {spec.key!r} is marked synthetic")
    raw_path = Path(raw_root) / spec.key / spec.filename
    extract_path = Path(extracted_root) / spec.key
    if force or not raw_path.exists():
        transport = _download_atomic(spec.url, raw_path)
    else:
        transport = {"resolved_url": spec.url, "content_type": None}
    digest = sha256_file(raw_path)
    if spec.expected_sha256 and digest.lower() != spec.expected_sha256.lower():
        raw_path.unlink(missing_ok=True)
        raise ProvenanceError(
            f"SHA-256 mismatch for {spec.key}: expected {spec.expected_sha256}, got {digest}"
        )
    if spec.extract:
        marker = extract_path / ".ritmagula-extracted"
        if force and extract_path.exists():
            raise ProvenanceError(
                f"refusing to overwrite extracted data; remove explicitly first: {extract_path}"
            )
        if not marker.exists():
            safe_extract_archive(raw_path, extract_path)
            marker.write_text(digest + "\n", encoding="utf-8")
        sample_count = count_samples(extract_path)
    else:
        sample_count = 1
    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        **asdict(spec),
        "synthetic": False,
        "accessed_at_utc": utc_now(),
        "resolved_url": transport["resolved_url"],
        "content_type": transport["content_type"],
        "sha256": digest,
        "bytes": raw_path.stat().st_size,
        "sample_count_on_disk": sample_count,
        "raw_path": str(raw_path.resolve()),
        "extracted_path": str(extract_path.resolve()) if spec.extract else None,
    }
    manifest_path = Path(manifest_root) / f"{spec.key}.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def load_natural_manifest(path: str | Path, *, verify_file: bool = True) -> dict[str, Any]:
    manifest_path = Path(path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProvenanceError(f"cannot read provenance manifest: {manifest_path}") from exc
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ProvenanceError("unsupported provenance schema")
    if manifest.get("synthetic") is not False:
        raise ProvenanceError("synthetic or unverified dataset is prohibited")
    required = ["url", "version", "license", "accessed_at_utc", "sha256", "sample_count_on_disk"]
    missing = [field for field in required if manifest.get(field) in (None, "")]
    if missing:
        raise ProvenanceError(f"provenance fields missing: {', '.join(missing)}")
    if verify_file:
        raw_files = manifest.get("raw_files")
        if raw_files:
            for descriptor in raw_files:
                raw_path = Path(descriptor["path"])
                if not raw_path.is_file():
                    raise ProvenanceError(f"dataset file missing: {raw_path}")
                if raw_path.stat().st_size != int(descriptor["bytes"]):
                    raise ProvenanceError(f"dataset size changed: {raw_path}")
                actual = sha256_file(raw_path)
                if actual != descriptor["sha256"]:
                    raise ProvenanceError(f"dataset checksum changed: {raw_path}")
            if aggregate_file_descriptors(raw_files) != manifest["sha256"]:
                raise ProvenanceError("multi-file dataset aggregate checksum changed")
        else:
            raw_path = Path(manifest["raw_path"])
            if not raw_path.is_file():
                raise ProvenanceError(f"dataset file missing: {raw_path}")
            actual = sha256_file(raw_path)
            if actual != manifest["sha256"]:
                raise ProvenanceError(f"dataset checksum changed: {raw_path}")
    return manifest


def require_natural_manifests(paths: Iterable[str | Path], *, verify_file: bool = True) -> list[dict[str, Any]]:
    manifests = [load_natural_manifest(path, verify_file=verify_file) for path in paths]
    if not manifests:
        raise ProvenanceError("at least one real dataset manifest is required")
    return manifests
