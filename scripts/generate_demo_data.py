from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ritmagula.features import FEATURE_NAMES  # noqa: E402


def clipped(rng: np.random.Generator, mean, sd, low, high, n):
    return np.clip(rng.normal(mean, sd, n), low, high)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic software-demonstration cohort.")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "demo_cohort.csv")
    parser.add_argument("--participants", type=int, default=2800)
    parser.add_argument("--seed", type=int, default=20260803)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    n = args.participants
    age = clipped(rng, 46, 14, 18, 79, n)
    sex = rng.choice(["female", "male"], size=n, p=[0.52, 0.48])
    bmi = clipped(rng, 25.8, 4.8, 16, 45, n)
    family = rng.binomial(1, np.clip(0.24 + 0.003 * (age - 40), 0.15, 0.45))
    hypertension_probability = 1 / (1 + np.exp(-(-3.2 + 0.045 * (age - 40) + 0.12 * (bmi - 25))))
    hypertension = rng.binomial(1, hypertension_probability)
    mean_steps = clipped(rng, 7200 - 42 * (age - 40) - 95 * (bmi - 25), 1900, 800, 18000, n)
    step_variability = clipped(rng, 0.32, 0.13, 0.05, 0.95, n)
    moderate = clipped(rng, 31 - 0.35 * (bmi - 25), 16, 0, 120, n)
    sedentary = clipped(rng, 520 + 7 * (bmi - 25) - 1.8 * moderate, 95, 180, 900, n)
    post_meal = clipped(rng, 13 + 0.10 * moderate - 0.025 * sedentary, 7, 0, 60, n)
    late_ratio = clipped(rng, 0.24 + 0.002 * (sedentary - 500), 0.16, 0, 0.9, n)
    meal_variability = clipped(rng, 48 + 32 * step_variability, 23, 5, 180, n)
    carbohydrate = clipped(rng, 235 + 0.35 * (bmi - 25), 55, 80, 500, n)
    sugary_days = clipped(rng, 2.2 + 0.006 * (carbohydrate - 220), 1.6, 0, 7, n)
    beverage_sugar = clipped(rng, 14 + 5.2 * sugary_days, 12, 0, 130, n)
    completeness = clipped(rng, 0.89, 0.075, 0.55, 1.0, n)

    latent = (
        -2.25
        + 0.034 * (age - 45)
        + 0.105 * (bmi - 25)
        + 0.72 * family
        + 0.48 * hypertension
        - 0.000075 * (mean_steps - 6500)
        + 0.68 * (step_variability - 0.32)
        - 0.015 * (moderate - 25)
        + 0.0017 * (sedentary - 500)
        - 0.026 * (post_meal - 10)
        + 0.85 * (late_ratio - 0.25)
        + 0.006 * (meal_variability - 50)
        + 0.0025 * (carbohydrate - 230)
        + 0.11 * (sugary_days - 2)
        + 0.009 * (beverage_sugar - 20)
        + rng.normal(0, 0.55, n)
    )
    probability = 1 / (1 + np.exp(-latent))
    label = rng.binomial(1, probability)

    matrix = np.column_stack(
        [
            age,
            bmi,
            family,
            hypertension,
            mean_steps,
            step_variability,
            moderate,
            sedentary,
            post_meal,
            late_ratio,
            meal_variability,
            carbohydrate,
            sugary_days,
            beverage_sugar,
            completeness,
        ]
    )
    missing_mask = rng.random(matrix.shape) < 0.025
    missing_mask[:, 0] = False
    missing_mask[:, -1] = False
    matrix[missing_mask] = np.nan

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["participant_id", "sex", "age_band", *FEATURE_NAMES, "label"])
        for index in range(n):
            age_band = "18-34" if age[index] < 35 else "35-54" if age[index] < 55 else "55-79"
            values = ["" if np.isnan(value) else f"{value:.8f}" for value in matrix[index]]
            writer.writerow(
                [f"SYN-{index + 1:05d}", sex[index], age_band, *values, int(label[index])]
            )
    print(
        f"wrote {n} synthetic participants to {args.output} "
        f"(sampled outcome prevalence={label.mean():.3f}; not clinical data)"
    )


if __name__ == "__main__":
    main()

