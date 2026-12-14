"""Tabular features, naive forecasts, Lasso, LightGBM and Random Forest."""

from __future__ import annotations

import numpy as np

from .merge_sources import STATIC
from .time_features import past_window_stats


class Tabular:
    """Feature rows for (series, target day) pairs, built from past values only."""

    def __init__(self, panel: dict, features: dict):
        self.panel = panel
        self.lags = features["lags"]
        self.regimes = features["regimes"]
        self.stats = {}
        for window in features["rolling_windows"]:
            mean, std = past_window_stats(panel["sales"], window)
            self.stats[f"sales_roll_mean_{window}"] = mean
            self.stats[f"sales_roll_std_{window}"] = std
        window = features["price_window"]
        mean, std = past_window_stats(panel["price"], window, panel["priced"])
        self.stats["price_roll_mean"] = mean
        self.stats["price_roll_std"] = std

    def build(self, series: np.ndarray, days: np.ndarray, regime: str):
        if (days < max(self.lags)).any():
            raise ValueError("target day earlier than the longest lag")
        panel = self.panel
        columns, names = [], []

        def add(name, values):
            names.append(name)
            columns.append(np.asarray(values, np.float32))

        static = panel["static"][series]
        for position, name in enumerate(STATIC):
            add(name, static[:, position])
        for lag in self.lags:
            add(f"sales_lag_{lag}", panel["sales"][series, days - lag])
        for name, table in self.stats.items():
            add(name, table[series, days])
        # the price of the target week is posted in advance, so it is known at forecast time
        price = panel["price"][series, days]
        add("price", price)
        add("priced", panel["priced"][series, days])
        mean = self.stats["price_roll_mean"][series, days]
        add("price_vs_recent", np.where(mean > 0, price / np.maximum(mean, 1e-6) - 1, 0))
        add("price_lag_7", panel["price"][series, days - 7])
        add("snap", panel["snap"][static[:, 4], days])
        for position, name in enumerate(panel["calendar_names"]):
            add(str(name), panel["calendar"][days, position])
        wanted = self.regimes[regime]
        for position, name in enumerate(panel["macro_names"]):
            if str(name).replace("_change", "") in wanted:
                add(str(name), panel["macro"][days, position])
        return np.stack(columns, axis=1), names


def sample_rows(n_series: int, days: np.ndarray, count: int, seed: int):
    rng = np.random.default_rng(seed)
    total = n_series * len(days)
    picked = rng.choice(total, size=min(count, total), replace=False)
    return picked // len(days), days[picked % len(days)]


def grid_rows(n_series: int, days: np.ndarray):
    """Every series on every day, series-major, so results reshape to (series, days)."""
    return np.repeat(np.arange(n_series), len(days)), np.tile(days, n_series)


def naive(panel: dict, days: np.ndarray, name: str) -> np.ndarray:
    sales = panel["sales"]
    if name == "last_value":
        return sales[:, days - 1]
    if name == "seasonal_naive":
        return sales[:, days - 7]
    if name == "mean_28":
        return past_window_stats(sales, 28)[0][:, days]
    raise ValueError(name)


class LassoModel:
    """Standardised inputs, one-hot store, department, category and state."""

    ONE_HOT = ("store", "dept", "category", "state")

    def __init__(self, alphas: list[float]):
        self.alphas = alphas

    def _design(self, x, names):
        keep = [i for i, n in enumerate(names) if n != "item" and n not in self.ONE_HOT]
        blocks = [(x[:, keep] - self.mean) / self.scale]
        for name, size in self.sizes.items():
            codes = x[:, names.index(name)].astype(int)
            blocks.append(np.eye(size, dtype=np.float32)[codes])
        return np.concatenate(blocks, axis=1)

    def fit(self, x, y, x_val, y_val, names):
        from sklearn.linear_model import Lasso

        keep = [i for i, n in enumerate(names) if n != "item" and n not in self.ONE_HOT]
        self.mean = x[:, keep].mean(0)
        self.scale = np.where(x[:, keep].std(0) > 0, x[:, keep].std(0), 1)
        self.sizes = {n: int(x[:, names.index(n)].max()) + 1 for n in self.ONE_HOT}
        design, design_val = self._design(x, names), self._design(x_val, names)
        best = None
        for alpha in self.alphas:
            model = Lasso(alpha=alpha, max_iter=2000).fit(design, y)
            score = float(np.sqrt(np.mean((model.predict(design_val) - y_val) ** 2)))
            if best is None or score < best[0]:
                best = (score, alpha, model)
        self.info = {"alpha": best[1], "validation_rmse_at_alpha": best[0]}
        self.model, self.names = best[2], names
        return self

    def predict(self, x):
        return self.model.predict(self._design(x, self.names))


class LightGBMModel:
    def __init__(self, params: dict, seed: int):
        self.params, self.seed = dict(params), seed

    def fit(self, x, y, x_val, y_val, names):
        import lightgbm as lgb

        stop = self.params.pop("early_stopping_rounds")
        self.model = lgb.LGBMRegressor(random_state=self.seed, verbose=-1, n_jobs=4,
                                       **self.params)
        self.model.fit(x, y, eval_set=[(x_val, y_val)], eval_metric="rmse",
                       feature_name=names, categorical_feature=list(STATIC),
                       callbacks=[lgb.early_stopping(stop, verbose=False)])
        self.info = {"best_iteration": int(self.model.best_iteration_ or 0)}
        return self

    def predict(self, x):
        return self.model.predict(x)


class ForestModel:
    def __init__(self, params: dict, seed: int):
        self.params = {k: v for k, v in params.items() if k != "train_rows"}
        self.seed = seed

    def fit(self, x, y, x_val, y_val, names):
        from sklearn.ensemble import RandomForestRegressor

        self.model = RandomForestRegressor(random_state=self.seed, n_jobs=4, **self.params)
        self.model.fit(x, y)
        self.info = {"trees": len(self.model.estimators_)}
        return self

    def predict(self, x):
        return self.model.predict(x)


def make_tabular_model(name: str, config: dict, seed: int):
    if name == "lasso":
        return LassoModel(config["lasso"]["alphas"])
    if name == "lightgbm":
        return LightGBMModel(config["lightgbm"], seed)
    if name == "random_forest":
        return ForestModel(config["random_forest"], seed)
    raise ValueError(name)
