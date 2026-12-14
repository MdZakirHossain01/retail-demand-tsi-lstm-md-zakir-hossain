import numpy as np
import pandas as pd
import pytest

from retail_demand_forecasting.baselines import Tabular
from retail_demand_forecasting.time_features import (
    add_lagged_features,
    add_rolling_features,
    past_window_stats,
    vintage_asof,
)


def frame():
    return pd.DataFrame({"item": ["a"] * 6 + ["b"] * 6,
                         "date": list(pd.date_range("2020-01-01", periods=6)) * 2,
                         "sales": np.arange(12.0)})


def test_lags_do_not_cross_series():
    out = add_lagged_features(frame(), ["item"], "sales", [1])
    assert np.isnan(out.sales_lag_1.iloc[6]) and out.sales_lag_1.iloc[7] == 6


def test_rolling_excludes_the_current_day_and_matches_the_array_version():
    out = add_rolling_features(frame(), ["item"], "sales", [3])
    assert out.sales_roll_mean_3.iloc[4] == pytest.approx(np.mean([1, 2, 3]))
    mean, _ = past_window_stats(np.arange(12.0).reshape(2, 6), 3)
    assert np.allclose(mean[:, 1:], out.sales_roll_mean_3.to_numpy().reshape(2, 6)[:, 1:])


def test_features_do_not_change_when_the_target_day_and_later_change(project):
    cfg, panel = project
    series, day = np.arange(8), np.full(8, 60)
    before, _ = Tabular(panel, cfg["features"]).build(series, day, "macro")
    altered = dict(panel, sales=panel["sales"].copy())
    altered["sales"][:, 60:] += 1000
    after, _ = Tabular(altered, cfg["features"]).build(series, day, "macro")
    assert np.array_equal(before, after)


def test_release_lag_blocks_later_snapshots():
    vintages = pd.DataFrame({
        "vintage_date": pd.to_datetime(["2020-01-06", "2020-01-13", "2020-01-13"]),
        "observation_date": pd.to_datetime(["2019-11-01", "2019-11-01", "2019-12-01"]),
        "value": [1.0, 1.0, 2.0]})
    out = vintage_asof(vintages, pd.DatetimeIndex(["2020-01-13", "2020-01-14"]))
    assert out.value.tolist() == [1.0, 2.0]


def test_no_snapshot_yet_is_an_error():
    vintages = pd.DataFrame({"vintage_date": pd.to_datetime(["2020-02-01"]),
                             "observation_date": pd.to_datetime(["2019-12-01"]), "value": [1.0]})
    with pytest.raises(ValueError):
        vintage_asof(vintages, pd.DatetimeIndex(["2020-01-01"]))
