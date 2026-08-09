"""Download a public Kaggle dataset archive with bounded-memory range requests.

The official Kaggle 1.8 client follows the archive redirect with a non-streaming
request, which can buffer multi-gigabyte datasets in RAM.  This downloader asks
the same public RPC for its signed object URL and downloads non-overlapping byte
ranges directly to resumable part files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


KAGGLE_DOWNLOAD_RPC = "https://api.kaggle.com/v1/datasets.DatasetApiService/DownloadDataset"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def signed_url(owner: str, dataset: str, version: int) -> tuple[str, int, str | None]:
    response = requests.post(
        KAGGLE_DOWNLOAD_RPC,
        json={
            "ownerSlug": owner,
            "datasetSlug": dataset,
            "datasetVersionNumber": version,
        },
        allow_redirects=False,
        timeout=60,
    )
    response.raise_for_status()
    if response.status_code not in {301, 302, 303, 307, 308} or "location" not in response.headers:
        raise RuntimeError("Kaggle did not return a signed archive redirect")
    url = response.headers["location"]
    metadata = requests.head(url, timeout=60)
    metadata.raise_for_status()
    if metadata.headers.get("accept-ranges", "").lower() != "bytes":
        raise RuntimeError("Kaggle archive does not support byte ranges")
    return url, int(metadata.headers["content-length"]), metadata.headers.get("etag")


def _download_part(url: str, path: Path, start: int, end: int) -> tuple[Path, int]:
    expected = end - start + 1
    if path.is_file() and path.stat().st_size == expected:
        return path, expected
    if path.exists():
        path.unlink()
    with requests.get(
        url,
        headers={"Range": f"bytes={start}-{end}"},
        stream=True,
        timeout=(30, 120),
    ) as response:
        response.raise_for_status()
        if response.status_code != 206:
            raise RuntimeError(f"range request returned HTTP {response.status_code}")
        content_range = response.headers.get("content-range", "")
        if not content_range.startswith(f"bytes {start}-{end}/"):
            raise RuntimeError(f"unexpected Content-Range: {content_range}")
        with path.open("wb") as handle:
            for chunk in response.iter_content(4 * 1024 * 1024):
                if chunk:
                    handle.write(chunk)
    actual = path.stat().st_size
    if actual != expected:
        raise RuntimeError(f"partial archive size mismatch for {path.name}: {actual} != {expected}")
    return path, actual


def download(owner: str, dataset: str, version: int, output: Path, workers: int) -> dict[str, object]:
    url, total, etag = signed_url(owner, dataset, version)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_file() and output.stat().st_size == total:
        return {
            "path": str(output.resolve()),
            "bytes": total,
            "sha256": sha256_file(output),
            "etag": etag,
            "reused": True,
        }
    if output.exists():
        output.unlink()

    workers = max(1, min(workers, 16))
    ranges: list[tuple[int, int, Path]] = []
    chunk_size = (total + workers - 1) // workers
    for index in range(workers):
        start = index * chunk_size
        if start >= total:
            break
        end = min(total - 1, start + chunk_size - 1)
        ranges.append((start, end, output.with_suffix(output.suffix + f".part{index:02d}")))

    completed = 0
    with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
        futures = {
            pool.submit(_download_part, url, part, start, end): (start, end, part)
            for start, end, part in ranges
        }
        for future in as_completed(futures):
            part, size = future.result()
            completed += size
            print(f"downloaded {part.name}: {size} bytes ({completed}/{total})", flush=True)

    with output.open("wb") as destination:
        for _, _, part in ranges:
            with part.open("rb") as source:
                shutil.copyfileobj(source, destination, length=8 * 1024 * 1024)
    if output.stat().st_size != total:
        raise RuntimeError(f"assembled archive size mismatch: {output.stat().st_size} != {total}")
    result = {
        "path": str(output.resolve()),
        "bytes": total,
        "sha256": sha256_file(output),
        "etag": etag,
        "reused": False,
    }
    for _, _, part in ranges:
        part.unlink()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("owner")
    parser.add_argument("dataset")
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    print(
        json.dumps(
            download(args.owner, args.dataset, args.version, args.output, args.workers),
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
