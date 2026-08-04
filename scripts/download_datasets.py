"""Download approved real datasets and produce immutable provenance manifests.

Examples:
  python scripts/download_datasets.py cgmacros
  python scripts/download_datasets.py nhanes
  python scripts/download_datasets.py uecfoodpixcomplete intfk_professional intfk_smartphone
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from ritmagula.provenance import DatasetSpec, download_dataset  # noqa: E402


def load_specs(config_path: Path) -> dict[str, DatasetSpec]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    specs = {
        key: DatasetSpec(key=key, **payload)
        for key, payload in config["datasets"].items()
    }
    for cycle, cycle_config in config["nhanes_cycles"].items():
        suffix = cycle_config["suffix"]
        for component in config["nhanes_components"]:
            key = f"nhanes_{suffix.lower()}_{component.lower()}"
            filename = f"{component}_{suffix}.XPT"
            specs[key] = DatasetSpec(
                key=key,
                title=f"NHANES {cycle} {component}",
                version=cycle,
                url=f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{cycle[:4]}/DataFiles/{filename}",
                filename=filename,
                license="United States public-domain data; cite NCHS",
                license_url="https://www.cdc.gov/other/agencymaterials.html",
                citation_url=f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{cycle[:4]}/DataFiles/{component}_{suffix}.htm",
                expected_samples=None,
                extract=False,
                redistribution_allowed=True,
                synthetic=False,
                notes=f"Role: {cycle_config['role']}. Participant-level merge key is SEQN.",
            )
    return specs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="+", help="dataset keys, or 'nhanes'/'all'")
    parser.add_argument("--root", type=Path, default=PROJECT / "data")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    specs = load_specs(PROJECT / "configs" / "datasets.json")
    selected: list[str] = []
    for item in args.datasets:
        if item == "all":
            selected.extend(specs)
        elif item == "nhanes":
            selected.extend(key for key in specs if key.startswith("nhanes_"))
        else:
            selected.append(item)
    selected = list(dict.fromkeys(selected))
    unknown = sorted(set(selected) - set(specs))
    if unknown:
        parser.error(f"unknown datasets: {', '.join(unknown)}")
    for key in selected:
        print(f"[{key}] downloading/verifying", flush=True)
        manifest = download_dataset(
            specs[key],
            args.root / "raw",
            args.root / "extracted",
            args.root / "manifests",
            force=args.force,
        )
        print(
            f"[{key}] {manifest['bytes']:,} bytes sha256={manifest['sha256']} "
            f"samples_on_disk={manifest['sample_count_on_disk']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
