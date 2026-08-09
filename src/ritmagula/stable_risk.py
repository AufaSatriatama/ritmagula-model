"""Deployable two-stage logistic fallback for temporally stable risk screening."""

from __future__ import annotations

try:
    import torch
    from torch import Tensor, nn
except ImportError as exc:  # pragma: no cover
    raise ImportError("install requirements-train.txt to use the stable risk model") from exc


class TwoStageRiskLogistic(nn.Module):
    """Normal-vs-dysglycemia followed by prediabetes-vs-diabetes-range.

    Preprocessing and Platt calibration are embedded in the graph. The input is
    the complete public risk feature vector, so the serving contract remains
    compatible with the LightGBM fallback.
    """

    def __init__(
        self,
        *,
        feature_indices: Tensor,
        dys_median: Tensor,
        dys_indicator_indices: Tensor,
        dys_center: Tensor,
        dys_scale: Tensor,
        dys_coefficient: Tensor,
        dys_intercept: Tensor,
        conditional_median: Tensor,
        conditional_indicator_indices: Tensor,
        conditional_center: Tensor,
        conditional_scale: Tensor,
        conditional_coefficient: Tensor,
        conditional_intercept: Tensor,
        dys_platt_slope: Tensor,
        dys_platt_intercept: Tensor,
        conditional_platt_slope: Tensor,
        conditional_platt_intercept: Tensor,
    ):
        super().__init__()
        values = locals().copy()
        values.pop("self")
        values.pop("__class__", None)
        for name, value in values.items():
            self.register_buffer(name, value.detach().clone())

    @staticmethod
    def _transform(
        selected: Tensor,
        median: Tensor,
        indicator_indices: Tensor,
        center: Tensor,
        scale: Tensor,
    ) -> Tensor:
        missing = torch.isnan(selected)
        filled = torch.where(missing, median.unsqueeze(0), selected)
        if indicator_indices.numel():
            indicators = torch.index_select(missing, 1, indicator_indices).to(filled.dtype)
            filled = torch.cat([filled, indicators], dim=1)
        return (filled - center.unsqueeze(0)) / scale.unsqueeze(0)

    def forward(self, features: Tensor) -> Tensor:
        selected = torch.index_select(features, 1, self.feature_indices)
        dys_values = self._transform(
            selected,
            self.dys_median,
            self.dys_indicator_indices,
            self.dys_center,
            self.dys_scale,
        )
        conditional_values = self._transform(
            selected,
            self.conditional_median,
            self.conditional_indicator_indices,
            self.conditional_center,
            self.conditional_scale,
        )
        dys_logit = dys_values @ self.dys_coefficient + self.dys_intercept
        conditional_logit = (
            conditional_values @ self.conditional_coefficient + self.conditional_intercept
        )
        dys_probability = torch.sigmoid(
            self.dys_platt_slope * dys_logit + self.dys_platt_intercept
        )
        conditional_probability = torch.sigmoid(
            self.conditional_platt_slope * conditional_logit
            + self.conditional_platt_intercept
        )
        normal = 1 - dys_probability
        prediabetes = dys_probability * (1 - conditional_probability)
        diabetes_range = dys_probability * conditional_probability
        return torch.stack([normal, prediabetes, diabetes_range], dim=1)
