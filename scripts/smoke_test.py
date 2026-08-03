from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ritmagula.engine import RiskEngine  # noqa: E402
from ritmagula.schemas import RiskRequest  # noqa: E402


def main() -> None:
    engine = RiskEngine.from_path(ROOT / "artifacts" / "model.json")
    complete = RiskRequest.model_validate_json(
        (ROOT / "examples" / "complete_request.json").read_text(encoding="utf-8")
    )
    insufficient = RiskRequest.model_validate_json(
        (ROOT / "examples" / "insufficient_request.json").read_text(encoding="utf-8")
    )
    first = engine.predict(complete)
    second = engine.predict(insufficient)
    assert first.status == "ok" and first.risk_probability is not None
    assert first.clinical_use_allowed is False
    assert second.status == "insufficient_data" and second.risk_probability is None
    print(
        json.dumps(
            {
                "complete": first.model_dump(mode="json"),
                "insufficient": second.model_dump(mode="json"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

