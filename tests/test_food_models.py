from __future__ import annotations

import pytest


torch = pytest.importorskip("torch")

from ritmagula.food_models import heteroscedastic_atwater_loss  # noqa: E402


def test_atwater_consistency_penalty_prefers_consistent_calories() -> None:
    targets = torch.tensor([[300.0, 250.0, 30.0, 20.0, 5.56]])
    means = torch.log1p(targets)
    variances = torch.zeros_like(targets)
    consistent, consistent_parts = heteroscedastic_atwater_loss(
        torch.cat([means, variances], dim=1), targets
    )
    inconsistent_means = means.clone()
    inconsistent_means[:, 1] = torch.log1p(torch.tensor([600.0]))
    inconsistent, inconsistent_parts = heteroscedastic_atwater_loss(
        torch.cat([inconsistent_means, variances], dim=1), targets
    )
    assert consistent_parts["atwater"] < inconsistent_parts["atwater"]
    assert consistent < inconsistent
