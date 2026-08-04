from __future__ import annotations

import numpy as np
import pytest

from ritmagula.calibration import conformal_prediction_set, conformal_quantile
from ritmagula.clinical_labels import fpg_class, hba1c_class


@pytest.mark.parametrize(
    ("value", "expected"),
    [(5.69, 0), (5.7, 1), (6.49, 1), (6.5, 2)],
)
def test_hba1c_boundaries(value: float, expected: int) -> None:
    assert hba1c_class(value) == expected


@pytest.mark.parametrize(("value", "expected"), [(99.9, 0), (100, 1), (125.9, 1), (126, 2)])
def test_fpg_boundaries(value: float, expected: int) -> None:
    assert fpg_class(value) == expected


def test_conformal_set_is_never_empty() -> None:
    calibration = np.array([[0.8, 0.1, 0.1], [0.1, 0.7, 0.2], [0.1, 0.2, 0.7]])
    labels = np.array([0, 1, 2])
    quantile = conformal_quantile(calibration, labels)
    assert conformal_prediction_set(np.array([0.34, 0.33, 0.33]), quantile)
