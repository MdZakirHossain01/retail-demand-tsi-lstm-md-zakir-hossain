"""Two-layer LSTM over a 28-day window, with embeddings for the series identifiers."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .merge_sources import STATIC
from .time_features import past_window_stats


class DemandLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dims=(128, 64), dropout=0.2, horizon=1):
        super().__init__()
        self.lstm1 = nn.LSTM(input_dim, hidden_dims[0], batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden_dims[0], hidden_dims[1], batch_first=True)
        self.dropout2 = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dims[1], horizon)

    def forward(self, x):
        x, _ = self.lstm1(x)
        x = self.dropout1(x)
        x, _ = self.lstm2(x)
        return self.head(self.dropout2(x[:, -1]))


class PanelLSTM(nn.Module):
    """One global model for all series: identifier embeddings are repeated on every step."""

    def __init__(self, step_dim: int, cardinalities: list[int], config: dict):
        super().__init__()
        sizes = [config["embeddings"][name] for name in STATIC]
        self.embeddings = nn.ModuleList(
            nn.Embedding(n, size) for n, size in zip(cardinalities, sizes))
        self.core = DemandLSTM(step_dim + sum(sizes), tuple(config["hidden_dims"]),
                               config["dropout"])

    def forward(self, steps, static):
        ids = torch.cat([table(static[:, i]) for i, table in enumerate(self.embeddings)], 1)
        ids = ids[:, None, :].expand(-1, steps.shape[1], -1)
        return self.core(torch.cat([steps, ids], 2)).squeeze(1)


class SequenceStore:
    """Holds the panel on the device and cuts windows out of it.

    The step for day d holds sales of day d-1 and the covariates of day d that are known
    on day d-1. The last step is the target day, so nothing observed on it enters.
    """

    def __init__(self, panel: dict, features: dict, regime: str, train_days: np.ndarray,
                 window: int, device: str):
        self.window, self.device = window, device
        sales, price, priced = panel["sales"], panel["price"], panel["priced"]
        # all scaling statistics come from training days only
        log_sales = np.log1p(sales)
        self.input_scale = fit_scale(log_sales[:, train_days])
        self.target_scale = float(sales[:, train_days].std() or 1.0)
        log_price = np.log1p(price)
        price_scale = fit_scale(log_price[:, train_days][priced[:, train_days]])
        recent = past_window_stats(price, features["price_window"], priced)[0]
        relative = np.where((recent > 0) & priced, price / np.maximum(recent, 1e-6) - 1, 0)
        lagged = np.zeros_like(sales)
        lagged[:, 1:] = scale(log_sales[:, :-1], self.input_scale)
        snap = panel["snap"][panel["static"][:, 4]]
        series = np.stack([lagged, scale(log_price, price_scale) * priced,
                           priced.astype(np.float32), relative.astype(np.float32), snap], axis=2)

        wanted = features["regimes"][regime]
        chosen = [i for i, n in enumerate(panel["macro_names"])
                  if str(n).replace("_change", "") in wanted]
        calendar = panel["calendar"].copy()
        year = list(panel["calendar_names"]).index("year")
        calendar[:, year] -= calendar[train_days, year].mean()
        macro = panel["macro"][:, chosen]
        if chosen:
            macro = (macro - macro[train_days].mean(0)) / np.where(
                macro[train_days].std(0) > 0, macro[train_days].std(0), 1)
        shared = np.concatenate([calendar, macro], axis=1).astype(np.float32)

        self.series = torch.from_numpy(series.astype(np.float32)).to(device)
        self.shared = torch.from_numpy(shared).to(device)
        self.static = torch.from_numpy(panel["static"].astype(np.int64)).to(device)
        self.target = torch.from_numpy(sales).to(device)
        self.step_dim = series.shape[2] + shared.shape[1]

    def batch(self, series: torch.Tensor, days: torch.Tensor):
        offsets = torch.arange(-self.window + 1, 1, device=self.device)
        index = days[:, None] + offsets
        steps = torch.cat([self.series[series[:, None], index], self.shared[index]], 2)
        return steps, self.static[series], self.target[series, days] / self.target_scale


def fit_scale(values: np.ndarray) -> tuple[float, float]:
    return float(values.mean()), float(values.std() or 1.0)


def scale(values: np.ndarray, stats: tuple[float, float]) -> np.ndarray:
    return ((values - stats[0]) / stats[1]).astype(np.float32)
