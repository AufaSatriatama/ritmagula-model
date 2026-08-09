"""Activate or roll back a checksum-verified research model artifact."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from ritmagula.release_control import activate_release, rollback_release  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["activate", "rollback"])
    parser.add_argument("service", choices=["risk", "food"])
    parser.add_argument("artifact_dir", nargs="?", type=Path)
    parser.add_argument("--allow-unpromoted-research", action="store_true")
    parser.add_argument("--registry", type=Path, default=PROJECT / "artifacts" / "release_registry.json")
    args = parser.parse_args()
    if args.action == "activate":
        if args.artifact_dir is None:
            parser.error("artifact_dir is required for activation")
        result = activate_release(
            args.registry,
            PROJECT / "artifacts",
            args.service,
            args.artifact_dir,
            allow_unpromoted_research=args.allow_unpromoted_research,
        )
    else:
        result = rollback_release(args.registry, PROJECT / "artifacts", args.service)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
