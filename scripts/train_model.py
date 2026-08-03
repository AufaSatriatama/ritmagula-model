from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ritmagula.training import train_and_evaluate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the RitmaGula baseline model.")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "demo_cohort.csv")
    parser.add_argument("--artifact", type=Path, default=ROOT / "artifacts" / "model.json")
    parser.add_argument("--evaluation", type=Path, default=ROOT / "artifacts" / "evaluation.json")
    parser.add_argument("--mode", choices=["demonstration", "research"], default="demonstration")
    parser.add_argument("--model-version", default="ritmagula-logit-demo-2026.08.03")
    parser.add_argument("--seed", type=int, default=20260803)
    args = parser.parse_args()
    artifact, evaluation = train_and_evaluate(
        args.data,
        args.artifact,
        args.evaluation,
        mode=args.mode,
        model_version=args.model_version,
        seed=args.seed,
    )
    summary = {
        "artifact": str(args.artifact),
        "evaluation": str(args.evaluation),
        "model_version": artifact["model_version"],
        "clinical_use_allowed": artifact["clinical_use_allowed"],
        "metrics": evaluation["evaluation_metrics"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

