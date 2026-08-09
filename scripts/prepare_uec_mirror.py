"""Verify and extract the commit-pinned UECFoodPixComplete Parquet mirror.

The authoritative dataset identity and license remain those of UEC. Hugging Face
is recorded strictly as a transport mirror because the official server is too slow
for this build environment. Every transport shard is checksummed.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, UnidentifiedImageError
import pyarrow.parquet as pq

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from ritmagula.provenance import aggregate_file_descriptors, sha256_file  # noqa: E402


REVISION = "184b0fcae54e865852d36da5a55e2c78c0c953f3"
FILES = [
    {
        "local": "train-00000.parquet",
        "remote": "data/train-00000-of-00002-69b61f0b2ca6df1d.parquet",
        "expected_rows": 4500,
        "expected_bytes": 348_359_306,
        "expected_sha256": "f8701a08600194454d1e4d0a165933b92bd934dd0158e1a126f4450fc4153f99",
    },
    {
        "local": "train-00001.parquet",
        "remote": "data/train-00001-of-00002-adab390aa0514a12.parquet",
        "expected_rows": 4500,
        "expected_bytes": 300_634_404,
        "expected_sha256": "c4bb8457a314ce391da10a3dfdb023026bf5dc77555b1c891b3e29d23e4e742f",
    },
    {
        "local": "validation.parquet",
        "remote": "data/validation-00000-of-00001-ac773bb7420c5ac2.parquet",
        "expected_rows": 1000,
        "expected_bytes": 72_982_688,
        "expected_sha256": "91a792de54d5705ba61b0e22b34d841a0ea5a3d782273acb4261857d7dcce98a",
    },
]


def validate_pair(image_bytes: bytes, mask_bytes: bytes) -> tuple[str, str]:
    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            image.verify()
            image_format = (image.format or "").upper()
            image_size = image.size
        with Image.open(io.BytesIO(mask_bytes)) as mask:
            mask.verify()
            mask_format = (mask.format or "").upper()
            mask_size = mask.size
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError("UEC mirror contains a corrupt image/mask pair") from exc
    if image_format != "JPEG" or mask_format != "PNG" or image_size != mask_size:
        raise ValueError("UEC mirror image/mask encoding or dimensions are invalid")
    return image_format, mask_format


def extract_parquet(path: Path, split: str, output: Path) -> tuple[int, set[int]]:
    image_dir = output / split / "img"
    mask_dir = output / split / "mask"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    rows = 0
    labels: set[int] = set()
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=16, columns=["image", "label"]):
        for row in batch.to_pylist():
            image_record, mask_record = row["image"], row["label"]
            image_bytes, mask_bytes = image_record["bytes"], mask_record["bytes"]
            validate_pair(image_bytes, mask_bytes)
            stem = Path(image_record["path"]).stem
            if stem != Path(mask_record["path"]).stem:
                raise ValueError("UEC mirror image and mask paths are misaligned")
            image_path, mask_path = image_dir / f"{stem}.jpg", mask_dir / f"{stem}.png"
            if image_path.exists() or mask_path.exists():
                raise ValueError(f"duplicate UEC sample identifier: {stem}")
            image_path.write_bytes(image_bytes)
            mask_path.write_bytes(mask_bytes)
            with Image.open(io.BytesIO(mask_bytes)) as mask:
                labels.update(int(value) for value in mask.getchannel("R").getdata())
            rows += 1
    return rows, labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=PROJECT / "data" / "raw" / "uecfoodpixcomplete_hf")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "data" / "extracted" / "uecfoodpixcomplete_hf")
    parser.add_argument("--manifest", type=Path, default=PROJECT / "data" / "manifests" / "uecfoodpixcomplete_hf.json")
    args = parser.parse_args()
    descriptors = []
    for item in FILES:
        path = args.raw_dir / item["local"]
        if not path.is_file():
            raise SystemExit(f"missing UEC transport shard: {path}")
        if path.stat().st_size != item["expected_bytes"]:
            raise SystemExit(
                f"unexpected byte count for {path.name}: {path.stat().st_size}; "
                f"expected {item['expected_bytes']}"
            )
        digest = sha256_file(path, chunk_size=1024 * 1024)
        if digest != item["expected_sha256"]:
            raise SystemExit(f"checksum mismatch for UEC transport shard: {path.name}")
        parquet = pq.ParquetFile(path)
        if parquet.metadata.num_rows != item["expected_rows"]:
            raise SystemExit(f"unexpected row count for {path.name}: {parquet.metadata.num_rows}")
        descriptors.append(
            {
                "path": str(path.resolve()),
                "name": path.name,
                "bytes": path.stat().st_size,
                "sha256": digest,
                "rows": parquet.metadata.num_rows,
                "url": f"https://huggingface.co/datasets/justinsiow/UECFOODPIXCOMPLETE/resolve/{REVISION}/{item['remote']}?download=true",
            }
        )

    if args.output_dir.exists():
        marker = args.output_dir / ".ritmagula-extracted"
        if not marker.exists() or marker.read_text(encoding="utf-8").strip() != aggregate_file_descriptors(descriptors):
            raise SystemExit(f"refusing to overwrite unverified extraction: {args.output_dir}")
    else:
        temporary = args.output_dir.with_name(args.output_dir.name + ".extracting")
        if temporary.exists():
            raise SystemExit(f"incomplete extraction exists; inspect and remove explicitly: {temporary}")
        train_count, train_labels = 0, set()
        for item, descriptor in zip(FILES[:2], descriptors[:2], strict=True):
            count, labels = extract_parquet(Path(descriptor["path"]), "train", temporary)
            train_count += count
            train_labels.update(labels)
        test_count, test_labels = extract_parquet(Path(descriptors[2]["path"]), "test", temporary)
        if train_count != 9000 or test_count != 1000:
            raise SystemExit("UEC extraction row count mismatch")
        all_labels = train_labels | test_labels
        if min(all_labels) != 0 or max(all_labels) > 102:
            raise SystemExit(f"UEC mask label range is invalid: {min(all_labels)}..{max(all_labels)}")
        (temporary / ".ritmagula-extracted").write_text(
            aggregate_file_descriptors(descriptors) + "\n",
            encoding="utf-8",
        )
        temporary.replace(args.output_dir)

    aggregate = aggregate_file_descriptors(descriptors)
    manifest = {
        "schema_version": 2,
        "key": "uecfoodpixcomplete_hf",
        "title": "UECFoodPixComplete (commit-pinned transport mirror)",
        "version": f"official-2020-10-22+hf-{REVISION[:12]}",
        "url": "https://mm.cs.uec.ac.jp/uecfoodpix/UECFOODPIXCOMPLETE.tar",
        "resolved_url": "https://huggingface.co/datasets/justinsiow/UECFOODPIXCOMPLETE",
        "citation_url": "https://mm.cs.uec.ac.jp/uecfoodpix/210110okamoto-ka_0.pdf",
        "doi": None,
        "license": "Non-commercial research only",
        "license_url": "https://mm.cs.uec.ac.jp/uecfoodpix/#agreement",
        "accessed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": aggregate,
        "sha256_scheme": "sha256(sorted(filename:bytes:file_sha256))",
        "bytes": sum(item["bytes"] for item in descriptors),
        "sample_count_on_disk": 10_000,
        "expected_samples": 10_000,
        "synthetic": False,
        "commercial_use_allowed": False,
        "redistribution_allowed": False,
        "raw_files": descriptors,
        "extracted_path": str(args.output_dir.resolve()),
        "transport_revision": REVISION,
        "transport_warning": "Community mirror used only as transport; authoritative identity/license/citation are UEC.",
        "notes": "9,000 official training pairs and 1,000 official test pairs; image/mask encoding, dimensions, row count and mask range verified.",
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(args.manifest), "sha256": aggregate, "samples": 10_000}, indent=2))


if __name__ == "__main__":
    main()
