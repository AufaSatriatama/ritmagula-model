"""Write the final, machine-readable test result used by the release report."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--passed", type=int, required=True)
    parser.add_argument("--failed", type=int, required=True)
    parser.add_argument("--duration-seconds", type=float, required=True)
    parser.add_argument("--command", default=".venv\\Scripts\\python.exe -m pytest -q")
    args = parser.parse_args()
    if args.passed < 0 or args.failed < 0 or args.duration_seconds < 0:
        raise SystemExit("test counts and duration must be non-negative")
    payload = {
        "passed": args.passed,
        "failed": args.failed,
        "duration_seconds": round(args.duration_seconds, 3),
        "command": args.command,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    target = PROJECT / "reports" / "test_summary.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
