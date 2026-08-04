"""Export deterministic OpenAPI contracts for the two deployable services."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
os.environ.setdefault("RITMAGULA_RISK_ARTIFACT_DIR", str(PROJECT / "artifacts" / "risk_v2"))
os.environ.setdefault("RITMAGULA_FOOD_ARTIFACT_DIR", str(PROJECT / "artifacts" / "food"))

from ritmagula.api import create_app as create_risk_app  # noqa: E402
from ritmagula.food_api import create_food_app  # noqa: E402


def write_contract(name: str, schema: dict[str, object]) -> None:
    target = PROJECT / "contracts" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_contract("openapi-risk-v2.json", create_risk_app().openapi())
    write_contract("openapi-food-v2.json", create_food_app().openapi())
