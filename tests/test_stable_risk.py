import json
from pathlib import Path

import torch

from ritmagula.stable_risk import TwoStageRiskLogistic


ROOT = Path(__file__).resolve().parents[1]


def test_two_stage_probability_is_finite_and_normalized_with_missing_input() -> None:
    zeros = torch.zeros(2)
    model = TwoStageRiskLogistic(
        feature_indices=torch.tensor([0, 1]),
        dys_median=zeros,
        dys_indicator_indices=torch.tensor([1]),
        dys_center=torch.zeros(3),
        dys_scale=torch.ones(3),
        dys_coefficient=torch.tensor([0.1, 0.2, 0.3]),
        dys_intercept=torch.tensor(0.0),
        conditional_median=zeros,
        conditional_indicator_indices=torch.tensor([1]),
        conditional_center=torch.zeros(3),
        conditional_scale=torch.ones(3),
        conditional_coefficient=torch.tensor([-0.1, 0.2, -0.3]),
        conditional_intercept=torch.tensor(0.0),
        dys_platt_slope=torch.tensor(1.0),
        dys_platt_intercept=torch.tensor(0.0),
        conditional_platt_slope=torch.tensor(1.0),
        conditional_platt_intercept=torch.tensor(0.0),
    )
    output = model(torch.tensor([[1.0, float("nan")], [2.0, 3.0]]))
    assert output.shape == (2, 3)
    assert torch.isfinite(output).all()
    assert torch.allclose(output.sum(dim=1), torch.ones(2), atol=1e-6)


def test_stable_risk_release_is_promoted_only_with_all_gates() -> None:
    manifest = json.loads((ROOT / "artifacts" / "risk_v2" / "manifest.json").read_text(encoding="utf-8"))
    metrics = json.loads((ROOT / "reports" / "risk_metrics.json").read_text(encoding="utf-8"))
    registry = json.loads((ROOT / "artifacts" / "release_registry.json").read_text(encoding="utf-8"))
    assert manifest["selected_model"] == "survey_weighted_two_stage_logistic_fallback"
    assert manifest["promoted_for_research_api"] is True
    assert all(manifest["release_gates"].values())
    assert manifest["release_gates"] == metrics["release_gates"]
    assert registry["active"]["risk"]["mode"] == "promoted"
    assert registry["active"]["risk"]["model_versions"] == manifest["model_versions"]
