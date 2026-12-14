"""Features that use only information available before the target day."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_lagged_features(df, group_cols, target_col, lags):
    out = df.sort_values(group_cols + ["date"]).copy()
    grouped = out.groupby(group_cols, sort=False)[target_col]
    for lag in lags:
        out[f"{target_col}_lag_{lag}"] = grouped.shift(lag)
    return out


def add_rolling_features(df, group_cols, target_col, windows):
    out = df.sort_values(group_cols + ["date"]).copy()
    shifted = out.groupby(group_cols, sort=False)[target_col].shift(1)
    for window in windows:
        out[f"{target_col}_roll_mean_{window}"] = (
            shifted.groupby([out[c] for c in group_cols], sort=False)
            .rolling(window, min_periods=1).mean()
            .reset_index(level=list(range(len(group_cols))), drop=True)
        )
    return out


def past_window_stats(values: np.ndarray, window: int, valid: np.ndarray | None = None):
    """Mean and standard deviation over days t-window..t-1 for each row of a 2-D array.

    Column t never sees column t. Days flagged invalid are left out; empty windows give 0.
    """
    x = values.astype(np.float64)
    keep = np.ones_like(x) if valid is None else valid.astype(np.float64)
    x = x * keep

    def windowed(a: np.ndarray) -> np.ndarray:
        total = np.concatenate([np.zeros((len(a), 1)), np.cumsum(a, axis=1)], axis=1)
        end = np.arange(a.shape[1])
        return total[:, end] - total[:, np.maximum(end - window, 0)]

    n = windowed(keep)
    mean = windowed(x) / np.maximum(n, 1)
    variance = windowed(x * x) / np.maximum(n, 1) - mean**2
    return mean.astype(np.float32), np.sqrt(np.maximum(variance, 0)).astype(np.float32)


def vintage_asof(vintages: pd.DataFrame, target_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """For each target day, the newest observation in the newest snapshot taken before it.

    A snapshot dated on or after the target day is never used, so a value published after
    the forecast origin (target day minus one) cannot appear.
    """
    latest = vintages.sort_values("observation_date").groupby("vintage_date")
    table = latest.tail(1).sort_values("vintage_date")
    previous = latest.tail(2).groupby("vintage_date").value.first()
    table = table.assign(change=table.value - previous.reindex(table.vintage_date).to_numpy())
    out = pd.merge_asof(
        pd.DataFrame({"date": target_dates}), table, left_on="date", right_on="vintage_date",
        direction="backward", allow_exact_matches=False)
    if out.value.isna().any():
        raise ValueError("no snapshot before some target dates")
    return out


def calendar_features(calendar: pd.DataFrame) -> pd.DataFrame:
    """Covariates known in advance for each target day."""
    date = calendar.date.dt
    out = pd.DataFrame(index=calendar.index)
    for name, value, period in (("weekday", date.day_of_week, 7), ("month", date.month - 1, 12),
                                ("week", date.isocalendar().week.astype(int) - 1, 52)):
        out[f"{name}_sin"] = np.sin(2 * np.pi * value / period)
        out[f"{name}_cos"] = np.cos(2 * np.pi * value / period)
    out["year"] = date.year
    for kind in ("Sporting", "Cultural", "National", "Religious"):
        out[f"event_{kind.lower()}"] = (
            (calendar.event_type_1 == kind) | (calendar.event_type_2 == kind)).astype(int)
    out["holiday_or_event"] = calendar.event_type_1.notna().astype(int)
    return out.astype("float32")
