import numpy as np
import pandas as pd
import pytest

from retail_demand_forecasting.splits import assert_chronological, make_folds, sequence_metadata

DATES = pd.date_range("2020-01-01", periods=100).strftime("%Y-%m-%d").to_numpy()


def test_folds_are_disjoint_ordered_and_rolling():
    folds = make_folds(DATES, DATES[-1], 10, 3, 28)
    for split in folds:
        assert_chronological(split)
        assert not set(split["train"]) & set(split["test"])
    assert folds[0]["test"][-1] < folds[1]["test"][0]
    assert folds[-1]["test"][-1] == 99


def test_overlap_is_detected():
    with pytest.raises(AssertionError):
        assert_chronological({"train": np.arange(10), "val": np.arange(9, 12),
                              "test": np.arange(12, 14)})


def test_too_many_folds_is_an_error():
    with pytest.raises(ValueError):
        make_folds(DATES, DATES[-1], 30, 3, 28)


def test_sequence_target_is_the_day_after_the_last_input(project):
    panel = project[1]
    meta = sequence_metadata(panel, np.array([0, 5]), np.array([40, 41]), 28)
    gap = pd.to_datetime(meta.target_date) - pd.to_datetime(meta.forecast_origin)
    assert (gap == pd.Timedelta(days=1)).all()
    assert meta.target_actual.iloc[1] == panel["sales"][5, 41]
