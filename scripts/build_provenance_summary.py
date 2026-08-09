"""Create a portable provenance summary without raw local paths."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
OMIT = {"raw_path", "extracted_path"}
KEEP = {
    "key", "title", "version", "url", "resolved_url", "citation_url", "doi",
    "license", "license_url", "accessed_at_utc", "sha256", "bytes",
    "sample_count_on_disk", "labeled_sample_count", "active_classes",
    "expected_samples", "synthetic", "notes",
    "transport_revision", "transport_warning", "sha256_scheme",
}


if __name__ == "__main__":
    entries = []
    for path in sorted((PROJECT / "data" / "manifests").glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("synthetic") is not False:
            raise SystemExit(f"synthetic or unverified manifest rejected: {path}")
        entries.append({key: value for key, value in manifest.items() if key in KEEP and key not in OMIT})
    summary = {
        "schema_version": 2,
        "synthetic": False,
        "clinical_use_allowed": False,
        "commercial_use_allowed": False,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "datasets_and_checkpoints": entries,
    }
    target = PROJECT / "artifacts" / "provenance_manifest.json"
    target.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{target}: {len(entries)} entries")
