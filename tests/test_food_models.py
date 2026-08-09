import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ritmagula.food_models import CGMacrosNutritionRegressor, segmentation_training_loss
from ritmagula.food_engine import FoodEngine
from scripts.train_food_segmentation import segmentation_metrics


ROOT = Path(__file__).resolve().parents[1]


def test_nutriconsistnet_mass_density_order_and_residual() -> None:
    model = CGMacrosNutritionRegressor()
    with torch.no_grad():
        model.density_head.weight.zero_()
        model.density_head.bias.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))
        model.cg_head.weight.zero_()
        model.cg_head.bias.zero_()
    latent = torch.zeros(2, 512)
    mass = torch.full((2, 1), 10.0)
    pretrained = model.pretrained_nutrients(latent, mass)
    expected = 10 * torch.nn.functional.softplus(torch.tensor([1.0, 3.0, 4.0, 2.0]))
    assert torch.allclose(pretrained[0], expected)

    output = model.predict_from_latent(latent, mass)
    assert torch.allclose(torch.expm1(output[0, 1:5]), expected, atol=1e-5)
    assert output.shape == (2, 10)


def test_segmentation_loss_uses_native_logit_grid_and_backpropagates() -> None:
    logits = torch.randn(2, 4, 8, 8, requires_grad=True)
    targets = torch.randint(0, 4, (2, 32, 32))
    weights = torch.ones(4)
    loss, dice = segmentation_training_loss(logits, targets, weights)
    assert torch.isfinite(loss)
    assert 0 <= float(dice.detach()) <= 1
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_segmentation_metrics_exclude_background_and_average_present_food_classes() -> None:
    confusion = np.zeros((103, 103), dtype=np.int64)
    confusion[0, 0] = 1000
    confusion[1, 1] = 80
    confusion[1, 2] = 20
    confusion[2, 2] = 50
    measured = segmentation_metrics(confusion)
    # class 1 IoU=0.8; class 2 IoU=50/(50+20)=5/7
    assert measured["miou"] == pytest.approx((0.8 + 5 / 7) / 2)
    assert measured["macro_dice"] == pytest.approx(((160 / 180) + (100 / 120)) / 2)


def test_nutrition_iteration_does_not_open_test_or_promote_failed_candidate() -> None:
    summary = json.loads((ROOT / "reports" / "nutrition_iteration_summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "artifacts" / "food" / "manifest.json").read_text(encoding="utf-8"))
    assert summary["synthetic"] is False
    assert summary["test_locked_for_new_candidates"] is True
    assert not all(summary["calibration_proxy_gates"].values())
    assert manifest["promotion"]["nutrition"] is False
    assert manifest["evaluation"]["nutrition_calibration_iterations"]["test_locked"] is True


def test_food_response_versions_only_name_active_components() -> None:
    engine = object.__new__(FoodEngine)
    engine.manifest = {
        "promotion": {"segmenter": True, "recognizer": False, "nutrition": False},
        "model_versions": {
            "segmenter": "uec-segformer-test",
            "recognizer": "experimental-recognizer",
            "nutrition": "experimental-nutrition",
        },
    }
    assert engine._active_model_versions() == {
        "segmenter": "uec-segformer-test",
        "recognizer": "not_promoted",
        "nutrition": "not_promoted",
    }
