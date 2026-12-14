"""Forecast accuracy measures."""

from __future__ import annotations

import numpy as np


def metrics(actual: np.ndarray, forecast: np.ndarray) -> dict:
    y = np.asarray(actual, np.float64).ravel()
    p = np.asarray(forecast, np.float64).ravel()
    if y.shape != p.shape:
        raise ValueError("actual and forecast differ in length")
    error = p - y
    positive = y > 0
    denominator = np.abs(y) + np.abs(p)
    total = ((y - y.mean()) ** 2).sum()
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        # MAPE is undefined at zero sales, so it covers only rows with sales
        "mape": float(np.mean(np.abs(error[positive]) / y[positive]) * 100)
        if positive.any() else float("nan"),
        "mape_rows": int(positive.sum()),
        "smape": float(np.mean(2 * np.abs(error[denominator > 0]) / denominator[denominator > 0])
                       * 100) if (denominator > 0).any() else float("nan"),
        "wape": float(np.abs(error).sum() / y.sum() * 100) if y.sum() > 0 else float("nan"),
        "r2": float(1 - (error**2).sum() / total) if total > 0 else float("nan"),
        "bias": float(error.mean()),
        "n": int(y.size),
    }
