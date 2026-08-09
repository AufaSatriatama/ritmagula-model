from __future__ import annotations

import pandas as pd

from ritmagula.nhanes import _diet_totals, aggregate_paxhr


def test_pax_aggregation_keeps_hour_contract() -> None:
    rows = []
    for day in range(1, 8):
        for hour in range(24):
            rows.append(
                {"SEQN": 1.0, "PAXDAYH": day, "PAXHOUR": hour, "PAXVMH": 60, "PAXMTSH": hour + day}
            )
    result = aggregate_paxhr(pd.DataFrame(rows))
    assert result.loc[0, "valid_activity_days"] == 7
    assert result.loc[0, "activity_hour_00"] == 4
    assert result.loc[0, "activity_missing_fraction"] == 0


def test_diet_totals_uses_actual_nhanes_total_kcal_columns() -> None:
    day1 = pd.DataFrame(
        {
            "SEQN": [1.0, 2.0],
            "DR1TKCAL": [1800.0, 2200.0],
            "DR1TCARB": [200.0, 250.0],
            "DR1TPROT": [70.0, 80.0],
            "DR1TTFAT": [60.0, 75.0],
            "DR1TSUGR": [80.0, 90.0],
            "DR1TFIBE": [25.0, 30.0],
        }
    )
    day2 = pd.DataFrame(
        {
            "SEQN": [1.0, 2.0],
            "DR2TKCAL": [2000.0, 2400.0],
            "DR2TCARB": [220.0, 270.0],
            "DR2TPROT": [75.0, 85.0],
            "DR2TTFAT": [65.0, 80.0],
            "DR2TSUGR": [85.0, 95.0],
            "DR2TFIBE": [27.0, 32.0],
        }
    )
    result = _diet_totals(day1, day2).set_index("SEQN")
    assert result.loc[1.0, "calories_mean"] == 1900.0
    assert result.loc[2.0, "calories_mean"] == 2300.0
    assert result["calories_mean"].notna().all()
    assert (result["nutrition_missing"] == 0).all()
