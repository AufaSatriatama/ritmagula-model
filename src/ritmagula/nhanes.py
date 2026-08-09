"""NHANES 2011-2014 preparation with participant-level filtering and hourly PAM features."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .risk_features import RISK_FEATURE_NAMES
from .provenance import load_natural_manifest


COMPONENTS = ["DEMO", "BMX", "GHB", "GLU", "DIQ", "BPQ", "DR1TOT", "DR2TOT", "PAXHD", "PAXHR"]


def _manifest(data_root: Path, suffix: str, component: str) -> Path:
    return data_root / "manifests" / f"nhanes_{suffix.lower()}_{component.lower()}.json"


def load_component(data_root: Path, suffix: str, component: str) -> pd.DataFrame:
    manifest = load_natural_manifest(_manifest(data_root, suffix, component))
    frame = pd.read_sas(manifest["raw_path"], format="xport", encoding="latin-1")
    frame.columns = [str(column).upper() for column in frame.columns]
    if "SEQN" not in frame.columns:
        raise ValueError(f"NHANES {component}_{suffix} has no SEQN")
    return frame


def _first_column(frame: pd.DataFrame, candidates: list[str]) -> str:
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
    raise ValueError(f"none of the required columns are present: {candidates}")


def _clock_hour(value: Any) -> int:
    if isinstance(value, bytes):
        value = value.decode("ascii", errors="ignore")
    if isinstance(value, str) and ":" in value:
        return int(value.split(":", 1)[0]) % 24
    if isinstance(value, str) and not value.strip():
        return 0
    if pd.isna(value):
        return 0
    # SAS time is represented as seconds after midnight when decoded numerically.
    return int(float(value) // 3600) % 24


def aggregate_paxhr(frame: pd.DataFrame, header: pd.DataFrame | None = None) -> pd.DataFrame:
    day = _first_column(frame, ["PAXDAYH", "PAXDAYG", "PAXDAY"])
    valid = _first_column(frame, ["PAXVMH"])
    mims = _first_column(frame, ["PAXMTSH"])
    if any(candidate in frame for candidate in ["PAXHOUR", "PAXHOURH", "PAXHOURG"]):
        hour = _first_column(frame, ["PAXHOUR", "PAXHOURH", "PAXHOURG"])
        clean = frame[["SEQN", day, hour, valid, mims]].copy()
    else:
        sequence = _first_column(frame, ["PAXSSNHP"])
        clean = frame[["SEQN", day, sequence, valid, mims]].copy()
        clean["_relative_hour"] = clean.groupby("SEQN", observed=True).cumcount()
        if header is not None and "PAXFTIME" in header:
            starts = header[["SEQN", "PAXFTIME"]].copy()
            starts["_start_hour"] = starts["PAXFTIME"].map(_clock_hour)
            clean = clean.merge(starts[["SEQN", "_start_hour"]], on="SEQN", how="left")
        else:
            clean["_start_hour"] = 0
        # Each row is one sequential hour (first/last may be partial). Clock-hour
        # alignment comes from the header first timestamp.
        clean["_clock_hour"] = (clean["_start_hour"].fillna(0).astype(int) + clean["_relative_hour"]) % 24
        hour = "_clock_hour"
    clean = clean[
        clean[hour].between(0, 23)
        & clean[valid].ge(50)
        & clean[mims].ge(0)
    ]
    per_day_hours = clean.groupby(["SEQN", day], observed=True)[hour].nunique()
    valid_days = per_day_hours[per_day_hours >= 10].reset_index()[["SEQN", day]]
    clean = clean.merge(valid_days, on=["SEQN", day], how="inner")
    pivot = clean.pivot_table(index="SEQN", columns=hour, values=mims, aggfunc="mean")
    for hour_value in range(24):
        if hour_value not in pivot.columns:
            pivot[hour_value] = np.nan
    pivot = pivot[range(24)].rename(columns={hour_value: f"activity_hour_{hour_value:02d}" for hour_value in range(24)})
    day_counts = valid_days.groupby("SEQN", observed=True)[day].nunique().rename("valid_activity_days")
    summary = pivot.join(day_counts).reset_index()
    hourly_columns = [f"activity_hour_{hour_value:02d}" for hour_value in range(24)]
    summary["activity_mean"] = summary[hourly_columns].mean(axis=1)
    summary["activity_cv"] = summary[hourly_columns].std(axis=1) / summary["activity_mean"].replace(0, np.nan)
    summary["activity_missing_fraction"] = summary[hourly_columns].isna().mean(axis=1)
    return summary


def _diet_totals(day1: pd.DataFrame, day2: pd.DataFrame) -> pd.DataFrame:
    nutrient_map = {
        # NHANES total-energy columns are DR1TKCAL/DR2TKCAL. The leading T is
        # part of the variable name (total kcal), unlike the previous DR1KCAL
        # typo which silently made calories 100% missing in both cycles.
        "TKCAL": "calories_mean",
        "TCARB": "carbohydrate_mean",
        "TPROT": "protein_mean",
        "TTFAT": "fat_mean",
        "TSUGR": "sugar_mean",
        "TFIBE": "fiber_mean",
    }
    result = pd.DataFrame({"SEQN": sorted(set(day1["SEQN"]) | set(day2["SEQN"]))})
    for suffix, output_name in nutrient_map.items():
        first_name = f"DR1{suffix}"
        second_name = f"DR2{suffix}"
        left = day1[["SEQN", first_name]].rename(columns={first_name: "day1"}) if first_name in day1 else pd.DataFrame(columns=["SEQN", "day1"])
        right = day2[["SEQN", second_name]].rename(columns={second_name: "day2"}) if second_name in day2 else pd.DataFrame(columns=["SEQN", "day2"])
        joined = left.merge(right, on="SEQN", how="outer")
        joined[output_name] = joined[["day1", "day2"]].mean(axis=1)
        result = result.merge(joined[["SEQN", output_name]], on="SEQN", how="left")
    result["confirmed_meal_days"] = 2.0
    result["nutrition_missing"] = result["calories_mean"].isna().astype(float)
    return result


def prepare_cycle(data_root: str | Path, suffix: str) -> tuple[pd.DataFrame, list[str]]:
    root = Path(data_root)
    frames = {component: load_component(root, suffix, component) for component in COMPONENTS}
    provenance = [str(_manifest(root, suffix, component).resolve()) for component in COMPONENTS]
    demo = frames["DEMO"]
    keep_demo = [column for column in ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH3", "RIDEXPRG", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"] if column in demo]
    cohort = demo[keep_demo].copy()
    cohort = cohort[cohort["RIDAGEYR"].between(20, 60)]
    if "RIDEXPRG" in cohort:
        cohort = cohort[cohort["RIDEXPRG"].ne(1) | cohort["RIDEXPRG"].isna()]
    diq = frames["DIQ"]
    exclusion_columns = [column for column in ["DIQ010", "DIQ050", "DIQ070"] if column in diq]
    diq_small = diq[["SEQN", *exclusion_columns]].copy()
    excluded = np.zeros(len(diq_small), dtype=bool)
    for column in exclusion_columns:
        excluded |= diq_small[column].eq(1).to_numpy()
    allowed_seqn = diq_small.loc[~excluded, "SEQN"]
    cohort = cohort[cohort["SEQN"].isin(allowed_seqn)]

    bmx = frames["BMX"][[
        column
        for column in ["SEQN", "BMXBMI", "BMXWAIST", "BMXHT"]
        if column in frames["BMX"]
    ]]
    ghb = frames["GHB"][[column for column in ["SEQN", "LBXGH"] if column in frames["GHB"]]]
    glu = frames["GLU"][[column for column in ["SEQN", "LBXGLU"] if column in frames["GLU"]]]
    bpq = frames["BPQ"][[column for column in ["SEQN", "BPQ020"] if column in frames["BPQ"]]]
    diet = _diet_totals(frames["DR1TOT"], frames["DR2TOT"])
    activity = aggregate_paxhr(frames["PAXHR"], frames["PAXHD"])
    cohort = (
        cohort.merge(bmx, on="SEQN", how="left")
        .merge(ghb, on="SEQN", how="inner")
        .merge(glu, on="SEQN", how="left")
        .merge(bpq, on="SEQN", how="left")
        .merge(diet, on="SEQN", how="left")
        .merge(activity, on="SEQN", how="inner")
    )
    cohort = cohort[cohort["LBXGH"].between(2, 20) & cohort["BMXBMI"].between(10, 80)]
    cohort["label"] = np.select(
        [cohort["LBXGH"] < 5.7, cohort["LBXGH"] < 6.5],
        [0, 1],
        default=2,
    ).astype(int)
    cohort["age_years"] = cohort["RIDAGEYR"]
    cohort["sex_male"] = cohort["RIAGENDR"].eq(1).astype(float)
    cohort["bmi"] = cohort["BMXBMI"]
    cohort["waist_circumference_cm"] = cohort.get(
        "BMXWAIST", pd.Series(index=cohort.index, dtype=float)
    )
    cohort["waist_to_height_ratio"] = cohort["waist_circumference_cm"] / cohort.get(
        "BMXHT", pd.Series(index=cohort.index, dtype=float)
    )
    cohort["family_history_diabetes"] = np.nan
    cohort["hypertension"] = cohort.get("BPQ020", pd.Series(index=cohort.index, dtype=float)).eq(1).astype(float)
    cohort["steps_mean"] = np.nan
    cohort["late_meal_ratio"] = np.nan
    cohort["family_history_missing"] = 1.0
    cohort["hypertension_missing"] = cohort.get("BPQ020", pd.Series(index=cohort.index, dtype=float)).isna().astype(float)
    cohort["waist_circumference_missing"] = cohort["waist_circumference_cm"].isna().astype(float)
    cohort["survey_weight"] = cohort["WTMEC2YR"].astype(float)
    cohort["fpg_label"] = np.select(
        [cohort["LBXGLU"] < 100, cohort["LBXGLU"] < 126],
        [0, 1],
        default=2,
    )
    cohort.loc[cohort["LBXGLU"].isna(), "fpg_label"] = np.nan
    missing_features = [name for name in RISK_FEATURE_NAMES if name not in cohort]
    if missing_features:
        raise ValueError(f"NHANES feature construction missed: {missing_features}")
    output_columns = [
        "SEQN",
        "label",
        "fpg_label",
        "LBXGH",
        "LBXGLU",
        "survey_weight",
        "SDMVPSU",
        "SDMVSTRA",
        "RIAGENDR",
        "RIDRETH3",
        *RISK_FEATURE_NAMES,
    ]
    return cohort[[column for column in output_columns if column in cohort]].reset_index(drop=True), provenance


def save_prepared_cycle(frame: pd.DataFrame, path: str | Path, provenance: list[str], suffix: str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    metadata: dict[str, Any] = {
        "schema_version": 2,
        "synthetic": False,
        "cycle_suffix": suffix,
        "participant_count": int(len(frame)),
        "class_counts": {str(key): int(value) for key, value in frame["label"].value_counts().sort_index().items()},
        "source_manifests": provenance,
        "feature_names": RISK_FEATURE_NAMES,
    }
    destination.with_suffix(".manifest.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
