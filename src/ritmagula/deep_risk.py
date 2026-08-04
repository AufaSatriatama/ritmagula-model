"""Gated multimodal ordinal fusion candidate used only if it beats LightGBM."""

from __future__ import annotations

try:
    import torch
    from torch import Tensor, nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    raise ImportError("install requirements-train.txt to train the deep fusion model") from exc


class CausalBlock(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        padding = 2 * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation, padding=padding)
        self.norm = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(0.15)
        self.padding = padding

    def forward(self, values: Tensor) -> Tensor:
        residual = values
        values = self.conv(values)
        values = values[:, :, : -self.padding] if self.padding else values
        return F.silu(self.norm(values)) + residual


class ActivityTCN(nn.Module):
    def __init__(self, channels: int = 32):
        super().__init__()
        self.input = nn.Conv1d(2, channels, 1)
        self.blocks = nn.Sequential(*(CausalBlock(channels, dilation) for dilation in [1, 2, 4, 8]))

    def forward(self, activity: Tensor, observed_mask: Tensor) -> Tensor:
        values = torch.stack([activity, observed_mask], dim=1)
        encoded = self.blocks(self.input(values))
        weights = observed_mask.unsqueeze(1)
        return (encoded * weights).sum(dim=2) / weights.sum(dim=2).clamp(min=1)


class GatedOrdinalFusion(nn.Module):
    def __init__(self, nutrition_features: int, static_features: int, embedding: int = 32):
        super().__init__()
        self.activity = ActivityTCN(embedding)
        self.nutrition = nn.Sequential(nn.Linear(nutrition_features * 2, 64), nn.SiLU(), nn.Dropout(0.2), nn.Linear(64, embedding))
        self.static = nn.Sequential(nn.Linear(static_features * 2, 64), nn.SiLU(), nn.Dropout(0.2), nn.Linear(64, embedding))
        self.gate = nn.Sequential(nn.Linear(embedding * 3 + 3, 64), nn.SiLU(), nn.Linear(64, 3))
        self.ordinal = nn.Linear(embedding, 2)

    def forward(
        self,
        activity: Tensor,
        activity_mask: Tensor,
        nutrition: Tensor,
        nutrition_mask: Tensor,
        static: Tensor,
        static_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        activity_embedding = self.activity(activity, activity_mask)
        nutrition_embedding = self.nutrition(torch.cat([nutrition, nutrition_mask], dim=1))
        static_embedding = self.static(torch.cat([static, static_mask], dim=1))
        availability = torch.stack(
            [
                activity_mask.mean(dim=1),
                nutrition_mask.mean(dim=1),
                static_mask.mean(dim=1),
            ],
            dim=1,
        )
        concatenated = torch.cat([activity_embedding, nutrition_embedding, static_embedding, availability], dim=1)
        gate_logits = self.gate(concatenated)
        gate_logits = gate_logits + torch.log(availability.clamp(min=1e-4))
        gates = torch.softmax(gate_logits, dim=1)
        fused = (
            gates[:, 0:1] * activity_embedding
            + gates[:, 1:2] * nutrition_embedding
            + gates[:, 2:3] * static_embedding
        )
        raw = self.ordinal(fused)
        first = raw[:, 0]
        second = first - F.softplus(raw[:, 1])
        cumulative = torch.stack([first, second], dim=1)
        return cumulative, gates


def ordinal_probabilities(cumulative_logits: Tensor) -> Tensor:
    exceed = torch.sigmoid(cumulative_logits)
    return torch.stack(
        [1 - exceed[:, 0], exceed[:, 0] - exceed[:, 1], exceed[:, 1]],
        dim=1,
    ).clamp(min=1e-7)


def ordinal_loss(cumulative_logits: Tensor, labels: Tensor, sample_weight: Tensor | None = None) -> Tensor:
    targets = torch.stack([(labels > 0).float(), (labels > 1).float()], dim=1)
    loss = F.binary_cross_entropy_with_logits(cumulative_logits, targets, reduction="none").mean(dim=1)
    if sample_weight is not None:
        return (loss * sample_weight).sum() / sample_weight.sum().clamp(min=1e-8)
    return loss.mean()
