"""A tiny synthetic panel written in the same file layout as the real sources."""

import json

import numpy as np
import pandas as pd
import pytest

from retail_demand_forecasting.config import load_config, path
from retail_demand_forecasting.data import write_manifest
from retail_demand_forecasting.merge_sources import build_panel

DAYS, ITEMS, STORES = 130, 4, {"CA_1": "CA", "TX_1": "TX"}


def write_sources(cfg):
    raw = path(cfg, "raw")
    rng = np.random.default_rng(0)
    dates = pd.date_range("2015-01-01", periods=DAYS)
    calendar = pd.DataFrame({
        "date": dates, "d": [f"d_{i + 1}" for i in range(DAYS)],
        "wm_yr_wk": 11500 + np.arange(DAYS) // 7,
        "event_type_1": [("Sporting" if i % 30 == 0 else None) for i in range(DAYS)],
        "event_type_2": None, "snap_CA": np.arange(DAYS) % 3 == 0,
        "snap_TX": np.arange(DAYS) % 5 == 0, "snap_WI": 0})
    calendar.to_csv(raw / "calendar.csv", index=False)
    sales, prices = [], []
    for store, state in STORES.items():
        for item in range(ITEMS):
            name = f"FOODS_1_{item:03d}"
            row = {"id": f"{name}_{store}", "item_id": name, "dept_id": "FOODS_1",
                   "cat_id": "FOODS", "store_id": store, "state_id": state}
            row.update({d: int(v) for d, v in zip(calendar.d, rng.poisson(1 + item, DAYS))})
            sales.append(row)
            prices += [{"store_id": store, "item_id": name, "wm_yr_wk": week,
                        "sell_price": 2.0 + item}
                       for week in calendar.wm_yr_wk.unique()]
    pd.DataFrame(sales).to_csv(raw / "sales_train_validation.csv", index=False)
    pd.DataFrame(prices).to_csv(raw / "sell_prices.csv", index=False)
    months = pd.date_range("2014-06-01", "2015-06-01", freq="MS")
    snapshots = pd.date_range("2014-12-01", "2015-06-01", freq="W-MON")
    for name in cfg["data"]["macro_series"]:
        rows = [{"vintage_date": s.date(), "observation_date": m.date(), "value": 100 + k}
                for s in snapshots for k, m in enumerate(months)
                if m + pd.DateOffset(months=2) <= s]
        pd.DataFrame(rows).to_csv(raw / f"alfred_{name}.csv", index=False)
    pd.DataFrame({"Month": ["May"], "YYYY": [2015], "ICS_ALL": [90]}).to_csv(
        raw / "michigan_ics.csv", index=False)


def tiny_config(root):
    cfg = load_config(root=root)
    cfg["data"].update(expected_products=ITEMS, expected_stores=len(STORES),
                       expected_days=DAYS, recent_days=DAYS)
    end = pd.date_range("2015-01-01", periods=DAYS)[-1]
    cfg["split"] = {
        "test_end": str(end.date()), "validation_end": str((end - pd.Timedelta(days=10)).date()),
        "train_end": str((end - pd.Timedelta(days=20)).date()), "rolling_origin": True,
        "folds": 2, "window_days": 10}
    models = cfg["models"]
    models["lstm"].update(batch_size=64, samples_per_epoch=256, epochs=2, hidden_dims=[8, 4])
    models["tabular"]["train_rows"] = 500
    models["lightgbm"].update(n_estimators=10, num_leaves=7, min_child_samples=5)
    models["random_forest"].update(n_estimators=3, train_rows=300, min_samples_leaf=5)
    models["lasso"]["alphas"] = [0.01]
    return cfg


@pytest.fixture(scope="session")
def project(tmp_path_factory):
    cfg = tiny_config(tmp_path_factory.mktemp("repo"))
    write_sources(cfg)
    write_manifest(cfg)
    panel = build_panel(cfg)
    assert json.dumps(sorted(panel))
    return cfg, panel
