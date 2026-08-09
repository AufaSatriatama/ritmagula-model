"""PyTorch training architectures; deployment uses their exported ONNX graphs."""

from __future__ import annotations

from typing import Any

try:
    import torch
    from torch import Tensor, nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover - only imported in training environment
    raise ImportError("install requirements-train.txt to use food training models") from exc


class EfficientNetV2Recognizer(nn.Module):
    def __init__(self, class_count: int, pretrained: bool = True):
        super().__init__()
        from torchvision.models import EfficientNet_V2_S_Weights, efficientnet_v2_s

        weights = EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None
        network = efficientnet_v2_s(weights=weights)
        input_features = network.classifier[-1].in_features
        network.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(input_features, class_count))
        self.network = network

    def forward(self, images: Tensor) -> Tensor:
        return self.network(images)

    def freeze_backbone(self) -> None:
        for parameter in self.network.features.parameters():
            parameter.requires_grad = False

    def unfreeze_last_stage(self) -> None:
        for parameter in self.network.features[-2:].parameters():
            parameter.requires_grad = True


class HeteroscedasticNutritionRegressor(nn.Module):
    """Five log-target means plus five log variances in API target order.

    Target order: mass_g, calories_kcal, carbohydrate_g, protein_g, fat_g.
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet50(weights=weights)
        feature_count = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(feature_count, 512),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(512, 10),
        )

    def forward(self, images: Tensor) -> Tensor:
        output = self.head(self.backbone(images))
        means = output[:, :5]
        log_variances = torch.clamp(output[:, 5:], -8, 6)
        return torch.cat([means, log_variances], dim=1)

    def load_nutrition5k_initialization(self, checkpoint: dict[str, Tensor]) -> dict[str, float | int]:
        own = self.state_dict()
        compatible: dict[str, Tensor] = {}
        for name, value in checkpoint.items():
            normalized = name.removeprefix("module.")
            for candidate in [normalized, normalized.replace("encoder.", "backbone."), normalized.replace("resnet.", "backbone.")]:
                if candidate in own and own[candidate].shape == value.shape:
                    compatible[candidate] = value
                    break
        self.load_state_dict(compatible, strict=False)
        backbone_keys = [name for name in own if name.startswith("backbone.")]
        loaded_backbone = sum(name in compatible for name in backbone_keys)
        return {
            "compatible_tensors": len(compatible),
            "backbone_fraction": loaded_backbone / max(len(backbone_keys), 1),
        }


class CGMacrosNutritionRegressor(nn.Module):
    """Nutrition5k mass-density model plus a CGMacros residual head.

    CGMacros does not provide measured food mass. The mass branch therefore remains
    frozen from the CC BY Nutrition5k checkpoint; calories and macronutrients are
    fine-tuned only from natural CGMacros labels. API output order remains
    mass, calories, carbohydrate, protein, fat (means then log variances).
    """

    MASS_LOG_VARIANCE = -4.22  # derived from the reported 26.2 g MAE / 216.3 g mean

    def __init__(self):
        super().__init__()
        from torchvision.models import resnet50

        backbone = resnet50(weights=None)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.trunk = nn.Sequential(nn.Linear(2048, 512), nn.ReLU(), nn.Dropout(0.20))
        self.mass_head = nn.Linear(512, 1)
        self.density_head = nn.Linear(512, 4)
        self.cg_head = nn.Linear(512, 8)
        self.register_buffer("mass_log_variance", torch.tensor([self.MASS_LOG_VARIANCE]))

    def load_nutrition5k_checkpoint(self, checkpoint: dict[str, Tensor]) -> dict[str, float | int]:
        own = self.state_dict()
        compatible = {
            name: value
            for name, value in checkpoint.items()
            if name in own and own[name].shape == value.shape
        }
        self.load_state_dict(compatible, strict=False)
        required = [
            name
            for name in own
            if name.startswith(("backbone.", "trunk.", "mass_head.", "density_head."))
        ]
        fraction = sum(name in compatible for name in required) / max(len(required), 1)
        if fraction < 0.99:
            raise ValueError(f"Nutrition5k checkpoint compatibility too low: {fraction:.3f}")
        for module in [self.backbone, self.trunk, self.mass_head, self.density_head]:
            for parameter in module.parameters():
                parameter.requires_grad = False
        return {"compatible_tensors": len(compatible), "frozen_checkpoint_fraction": fraction}

    def encode(self, images: Tensor) -> tuple[Tensor, Tensor]:
        features = self.backbone(images)
        latent = self.trunk(features)
        # NutriConsistNet v2 decomposes totals as mass * per-gram density.
        # Softplus is required for both branches: it keeps outputs positive and,
        # unlike a hard clamp, preserves the checkpoint's learned gradients.
        mass = F.softplus(self.mass_head(latent)).clamp(min=1.0)
        return latent, mass

    def pretrained_nutrients(self, latent: Tensor, mass: Tensor) -> Tensor:
        """Return Nutrition5k totals in CGMacros order: kcal, carb, protein, fat."""
        density = F.softplus(self.density_head(latent))
        checkpoint_order = mass * density  # calories, fat, carbohydrate, protein
        return checkpoint_order[:, [0, 2, 3, 1]]

    def predict_from_latent(self, latent: Tensor, mass: Tensor) -> Tensor:
        head = self.cg_head(latent)
        pretrained = self.pretrained_nutrients(latent, mass)
        # Fine-tune log-residuals rather than discarding the real Nutrition5k
        # signal and fitting an unconstrained head from the small CGMacros set.
        nutrient_means = torch.log1p(pretrained) + head[:, :4]
        nutrient_log_variances = torch.clamp(head[:, 4:], -8, 6)
        mass_mean = torch.log1p(mass)
        mass_log_variance = self.mass_log_variance.expand(mass.shape[0], 1)
        means = torch.cat([mass_mean, nutrient_means], dim=1)
        log_variances = torch.cat([mass_log_variance, nutrient_log_variances], dim=1)
        return torch.cat([means, log_variances], dim=1)

    def forward(self, images: Tensor) -> Tensor:
        latent, mass = self.encode(images)
        return self.predict_from_latent(latent, mass)


def cgmacros_nutrition_loss(
    output: Tensor,
    targets: Tensor,
    *,
    atwater_weight: float = 0.10,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Loss for CGMacros target order calories, carbohydrate, protein, fat."""
    if output.shape[-1] != 10 or targets.shape[-1] != 4:
        raise ValueError("CGMacros nutrition tensors have invalid target width")
    means = output[:, 1:5]
    log_variances = output[:, 6:10]
    log_targets = torch.log1p(torch.clamp(targets, min=0))
    heteroscedastic = 0.5 * (
        torch.exp(-log_variances) * (log_targets - means) ** 2 + log_variances
    )
    natural = torch.expm1(means).clamp(min=0)
    atwater = 4 * natural[:, 1] + 4 * natural[:, 2] + 9 * natural[:, 3]
    consistency = F.smooth_l1_loss(natural[:, 0], atwater)
    loss = heteroscedastic.mean() + atwater_weight * consistency / 100.0
    return loss, {"heteroscedastic": heteroscedastic.mean(), "atwater": consistency}


def heteroscedastic_atwater_loss(
    output: Tensor,
    targets: Tensor,
    *,
    atwater_weight: float = 0.10,
) -> tuple[Tensor, dict[str, Tensor]]:
    if output.shape[-1] != 10 or targets.shape[-1] != 5:
        raise ValueError("nutrition tensors have invalid target width")
    log_targets = torch.log1p(torch.clamp(targets, min=0))
    means, log_variances = output[:, :5], output[:, 5:]
    heteroscedastic = 0.5 * (torch.exp(-log_variances) * (log_targets - means) ** 2 + log_variances)
    predicted = torch.expm1(means).clamp(min=0)
    atwater = 4 * predicted[:, 2] + 4 * predicted[:, 3] + 9 * predicted[:, 4]
    consistency = F.smooth_l1_loss(predicted[:, 1], atwater)
    loss = heteroscedastic.mean() + atwater_weight * consistency / 100.0
    return loss, {"heteroscedastic": heteroscedastic.mean(), "atwater": consistency}


def build_deeplabv3_mobilenet(class_count: int, pretrained: bool = True) -> nn.Module:
    from torchvision.models.segmentation import (
        DeepLabV3_MobileNet_V3_Large_Weights,
        deeplabv3_mobilenet_v3_large,
    )

    weights = DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    model = deeplabv3_mobilenet_v3_large(weights=weights)
    input_channels = model.classifier[-1].in_channels
    model.classifier[-1] = nn.Conv2d(input_channels, class_count, kernel_size=1)

    class OutputOnly(nn.Module):
        def __init__(self, wrapped: nn.Module):
            super().__init__()
            self.wrapped = wrapped

        def forward(self, images: Tensor) -> Tensor:
            return self.wrapped(images)["out"]

    return OutputOnly(model)


def build_segformer_b0(
    class_count: int,
    pretrained: bool = True,
    checkpoint: str = "nvidia/segformer-b0-finetuned-ade-512-512",
    local_files_only: bool = True,
) -> nn.Module:
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    if pretrained:
        return SegformerForSemanticSegmentation.from_pretrained(
            checkpoint,
            num_labels=class_count,
            ignore_mismatched_sizes=True,
            local_files_only=local_files_only,
        )
    return SegformerForSemanticSegmentation(SegformerConfig(num_labels=class_count))


def segmentation_logits(model: nn.Module, images: Tensor) -> Tensor:
    output: Any = model(images)
    if isinstance(output, Tensor):
        return output
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, dict) and "out" in output:
        return output["out"]
    raise TypeError("unknown segmentation model output")


def segmentation_training_loss(
    logits: Tensor,
    targets: Tensor,
    class_weights: Tensor,
    *,
    dice_weight: float = 0.30,
) -> tuple[Tensor, Tensor]:
    """CE + foreground Dice at the model's native output resolution.

    SegFormer predicts at one quarter of the input resolution. Upsampling all
    103 score maps before constructing a one-hot target increases CPU memory and
    work by roughly 16x. Nearest-neighbour downsampling of the categorical mask
    gives the equivalent supervision grid while full-resolution evaluation is
    still performed separately.
    """
    if targets.ndim != 3 or logits.ndim != 4:
        raise ValueError("segmentation tensors must be BCHW logits and BHW targets")
    if logits.shape[0] != targets.shape[0]:
        raise ValueError("segmentation batch sizes do not match")
    if logits.shape[-2:] != targets.shape[-2:]:
        targets = F.interpolate(
            targets.unsqueeze(1).float(),
            size=logits.shape[-2:],
            mode="nearest",
        ).squeeze(1).long()
    cross_entropy = F.cross_entropy(logits, targets, weight=class_weights)
    probabilities = torch.softmax(logits, dim=1)
    one_hot = F.one_hot(targets, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
    intersection = (probabilities[:, 1:] * one_hot[:, 1:]).sum(dim=(0, 2, 3))
    denominator = (probabilities[:, 1:] + one_hot[:, 1:]).sum(dim=(0, 2, 3))
    present = one_hot[:, 1:].sum(dim=(0, 2, 3)) > 0
    dice_loss = (
        1 - ((2 * intersection[present] + 1) / (denominator[present] + 1)).mean()
        if torch.any(present)
        else cross_entropy.new_zeros(())
    )
    return cross_entropy + dice_weight * dice_loss, dice_loss
