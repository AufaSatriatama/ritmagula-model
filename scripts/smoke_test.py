"""Native smoke test for the checksum-verified risk artifact and v2 contract."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ritmagula.risk_engine_v2 import RiskEngineV2  # noqa: E402
from ritmagula.schemas import RiskRequestV2  # noqa: E402


if __name__ == "__main__":
    engine = RiskEngineV2(ROOT / "artifacts" / "risk_v2")
    complete = RiskRequestV2.model_validate_json(
        (ROOT / "examples" / "risk_v2_complete.json").read_text(encoding="utf-8")
    )
    incomplete = RiskRequestV2.model_validate_json(
        (ROOT / "examples" / "risk_v2_incomplete.json").read_text(encoding="utf-8")
    )
    complete_result = engine.predict(complete)
    incomplete_result = engine.predict(incomplete)
    assert complete_result.status == "ok"
    assert not complete_result.clinical_use_allowed
    assert incomplete_result.status == "abstained"
    print(
        json.dumps(
            {"complete": complete_result.model_dump(mode="json"), "incomplete": incomplete_result.model_dump(mode="json")},
            indent=2,
        )
    )
