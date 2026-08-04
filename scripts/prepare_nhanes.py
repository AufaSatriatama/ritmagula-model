from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from ritmagula.nhanes import prepare_cycle, save_prepared_cycle  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=PROJECT / "data")
    args = parser.parse_args()
    for suffix in ["G", "H"]:
        print(f"Preparing NHANES cycle {suffix}", flush=True)
        frame, provenance = prepare_cycle(args.data_root, suffix)
        destination = args.data_root / "processed" / f"nhanes_{suffix.lower()}.csv"
        save_prepared_cycle(frame, destination, provenance, suffix)
        print(f"{suffix}: n={len(frame)} classes={frame['label'].value_counts().sort_index().to_dict()}", flush=True)


if __name__ == "__main__":
    main()
