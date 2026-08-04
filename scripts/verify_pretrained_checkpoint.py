"""Verify and document the Nutrition5k-derived CC BY initialization checkpoint."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from ritmagula.provenance import sha256_file  # noqa: E402

EXPECTED_SHA256 = "a2e35b7e76516c36b3e69446aa0295180406b96a58b9f91eaf3270d135536a9b"
URL = "https://huggingface.co/arunapb/nutriconsistnet/resolve/main/nutriconsistnet_v2.pt"


if __name__ == "__main__":
    checkpoint = PROJECT / "data" / "raw" / "nutrition5k_checkpoint" / "nutriconsistnet_v2.pt"
    digest = sha256_file(checkpoint)
    if digest != EXPECTED_SHA256:
        raise SystemExit(f"checkpoint SHA-256 mismatch: {digest}")
    manifest = {
        "schema_version": 2,
        "key": "nutrition5k_nutriconsistnet_initialization",
        "title": "NutriConsistNet v2 checkpoint trained on Nutrition5k",
        "version": "v2",
        "url": URL,
        "citation_url": "https://github.com/google-research-datasets/Nutrition5k",
        "model_card_url": "https://huggingface.co/arunapb/nutriconsistnet",
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "synthetic": False,
        "clinical_use_allowed": False,
        "accessed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": digest,
        "bytes": checkpoint.stat().st_size,
        "raw_path": str(checkpoint.resolve()),
        "auxiliary_files": [
            {
                "path": str((checkpoint.parent / "train_means.npy").resolve()),
                "bytes": 148,
                "sha256": "267ea7e60f7a0bad6d29118c7340f3a334c15a3fcf91575efd36e9d65b7e89a8",
                "used_by_v2_finetune": False,
            }
        ],
        "notes": "Initialization only; the 181 GB Nutrition5k archive was not downloaded. Promotion requires CGMacros evaluation.",
    }
    output = PROJECT / "data" / "manifests" / "nutrition5k_checkpoint.json"
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"verified": True, "sha256": digest, "bytes": checkpoint.stat().st_size}))
