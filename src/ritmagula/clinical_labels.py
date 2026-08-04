"""Centralized outcome definitions used in every evaluation."""

from __future__ import annotations

import math


def hba1c_class(hba1c_percent: float) -> int:
    if not math.isfinite(hba1c_percent) or not 2 <= hba1c_percent <= 20:
        raise ValueError("HbA1c value is outside the analyzable range")
    if hba1c_percent < 5.7:
        return 0
    if hba1c_percent < 6.5:
        return 1
    return 2


def fpg_class(fasting_glucose_mg_dl: float) -> int:
    if not math.isfinite(fasting_glucose_mg_dl) or not 20 <= fasting_glucose_mg_dl <= 800:
        raise ValueError("fasting glucose value is outside the analyzable range")
    if fasting_glucose_mg_dl < 100:
        return 0
    if fasting_glucose_mg_dl < 126:
        return 1
    return 2
