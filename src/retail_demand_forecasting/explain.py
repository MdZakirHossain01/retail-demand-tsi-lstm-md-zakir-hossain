"""Permutation importance: shuffle one group of inputs and measure how much RMSE rises."""

from __future__ import annotations

import numpy as np

from .baselines import sample_rows

GROUPS = {
    "recent sales": ("sales_",),
    "price": ("price",),
    "calendar and events": ("weekday", "month", "week_", "year", "event", "holiday", "snap"),
    "identifiers": ("item", "store", "dept", "category", "state"),
    "tsi": ("tsi",),
    "cpi": ("cpi",),
    "sentiment": ("ics",),
    "unemployment": ("unemployment",),
}


def group_of(name: str) -> str:
    for group, prefixes in GROUPS.items():
        if name.startswith(prefixes):
            return group
    raise ValueError(f"feature {name} has no group")


def permutation_importance(model, builder, panel: dict, days: np.ndarray, regime: str,
                           rows: int = 100_000, seed: int = 0) -> dict:
    """Rows are shuffled across both series and days within the sample."""
    series, targets = sample_rows(len(panel["sales"]), days, rows, seed)
    x, names = builder.build(series, targets, regime)
    y = panel["sales"][series, targets]

    def rmse(matrix):
        return float(np.sqrt(np.mean((np.clip(model.predict(matrix), 0, None) - y) ** 2)))

    base = rmse(x)
    rng = np.random.default_rng(seed)
    out = {}
    for group in GROUPS:
        columns = [i for i, n in enumerate(names) if group_of(n) == group]
        if columns:
            shuffled = x.copy()
            shuffled[:, columns] = x[rng.permutation(len(x))][:, columns]
            out[group] = rmse(shuffled) - base
    return out
