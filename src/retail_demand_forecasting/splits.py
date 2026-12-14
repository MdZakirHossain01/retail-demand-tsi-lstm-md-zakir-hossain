"""Chronological rolling-origin folds. There is no random splitting anywhere."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_folds(dates: np.ndarray, test_end: str, window: int, folds: int,
               first_target: int) -> list[dict]:
    """Fold `folds` is the latest one. Each has train, then validation, then test days."""
    index = pd.DatetimeIndex(dates)
    last = int(index.get_loc(pd.Timestamp(test_end)))
    out = []
    for fold in range(1, folds + 1):
        test_last = last - (folds - fold) * window
        test_first = test_last - window + 1
        val_first = test_first - window
        if val_first <= first_target:
            raise ValueError("not enough history for this many folds")
        out.append({
            "fold": fold,
            "train": np.arange(first_target, val_first),
            "val": np.arange(val_first, test_first),
            "test": np.arange(test_first, test_last + 1),
        })
    return out


def assert_chronological(split: dict) -> None:
    if not (split["train"].max() < split["val"].min() <= split["val"].max() < split["test"].min()):
        raise AssertionError("train, validation and test overlap or are out of order")


def sequence_metadata(panel: dict, series: np.ndarray, targets: np.ndarray,
                      window: int) -> pd.DataFrame:
    """One row per (series, target day) with the dates its input covers."""
    if (targets < window).any():
        raise ValueError("target without a full history window")
    static, dates = panel["static"][series], panel["dates"]
    return pd.DataFrame({
        "product_id": panel["labels_item"][static[:, 0]],
        "store_id": panel["labels_store"][static[:, 1]],
        "state": panel["labels_state"][static[:, 4]],
        "sequence_start": dates[targets - window],
        "forecast_origin": dates[targets - 1],
        "target_date": dates[targets],
        "target_actual": panel["sales"][series, targets],
    })
