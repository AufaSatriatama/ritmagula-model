from __future__ import annotations

import pandas as pd

from ritmagula.nhanes import aggregate_paxhr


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
