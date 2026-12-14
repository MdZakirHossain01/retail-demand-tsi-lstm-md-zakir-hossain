"""Explicit-key merges with an audit, then a compact series-by-day panel."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import path
from .data import load_calendar, load_prices, load_sales, load_vintages
from .time_features import calendar_features, vintage_asof

STATIC = ("item", "store", "dept", "category", "state")
ID_COLUMNS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]


def merge_calendar_macro(calendar: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    out = calendar.merge(macro, on="date", how="left", validate="one_to_one")
    if len(out) != len(calendar):
        raise ValueError("row count changed when joining macro data")
    return out


def merge_store(sales: pd.DataFrame, days: pd.DataFrame, prices: pd.DataFrame):
    """Long table for one store: sales, then calendar on day, then price on store-item-week."""
    long = sales.melt(id_vars=ID_COLUMNS, value_vars=list(days.d), var_name="d",
                      value_name="sales")
    expected = len(long)
    long = long.merge(days[["d", "date", "wm_yr_wk"]], on="d", how="left",
                      validate="many_to_one")
    long = long.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left",
                      validate="many_to_one")
    unpriced = long.sell_price.isna()
    audit = {
        "store_id": sales.store_id.iloc[0], "rows_before": expected, "rows_after": len(long),
        "duplicate_keys": int(long.duplicated(["item_id", "store_id", "date"]).sum()),
        "unmatched_calendar": int(long.date.isna().sum()),
        "rows_without_price": int(unpriced.sum()),
        "sales_on_unpriced_rows": float(long.sales[unpriced].sum()),
        "missing_sales": int(long.sales.isna().sum()),
    }
    if audit["rows_after"] != expected or audit["duplicate_keys"]:
        raise ValueError(f"merge changed the grain: {audit}")
    return long, audit


def build_panel(cfg: dict) -> dict:
    ds = cfg["data"]
    calendar = load_calendar(cfg)
    sales = load_sales(cfg)
    prices = load_prices(cfg)
    day_columns = [c for c in sales.columns if c.startswith("d_")]
    if len(day_columns) != ds["expected_days"]:
        raise ValueError(f"expected {ds['expected_days']} days, found {len(day_columns)}")
    keep = day_columns[-ds["recent_days"]:]
    days = calendar.set_index("d").loc[keep].reset_index()
    dates = pd.DatetimeIndex(days.date)

    macro = pd.DataFrame({"date": dates})
    availability = []
    for name in ds["macro_series"]:
        used = vintage_asof(load_vintages(cfg, name), dates)
        macro[name] = used.value.to_numpy()
        macro[f"{name}_change"] = used.change.to_numpy()
        staleness = (used.date - used.observation_date).dt.days
        availability.append({
            "variable": name, "series": ds["macro_series"][name],
            "native_frequency": "monthly", "daily_alignment": "forward fill from snapshot",
            "min_days_snapshot_before_target": int((used.date - used.vintage_date).dt.days.min()),
            "min_observation_age_days": int(staleness.min()),
            "max_observation_age_days": int(staleness.max()),
            "distinct_values_used": int(used.value.nunique()),
            "rows_using_future_snapshot": int((used.vintage_date >= used.date).sum()),
            "rows_using_reconstructed_snapshot":
                int(used["reconstructed"].sum()) if "reconstructed" in used else 0,
        })
    enriched = merge_calendar_macro(days, macro)

    n, t = len(sales), len(keep)
    target = np.zeros((n, t), np.float32)
    price = np.full((n, t), np.nan, np.float32)
    audits = []
    row_of = pd.Series(np.arange(n), index=pd.MultiIndex.from_frame(sales[["item_id", "store_id"]]))
    column_of = pd.Series(np.arange(t), index=pd.Index(keep))
    for store, block in sales.groupby("store_id", sort=True):
        long, audit = merge_store(block[ID_COLUMNS + keep], days, prices[prices.store_id == store])
        audits.append(audit)
        rows = row_of.loc[pd.MultiIndex.from_frame(long[["item_id", "store_id"]])].to_numpy()
        columns = column_of.loc[long.d].to_numpy()
        target[rows, columns] = long.sales.to_numpy(np.float32)
        price[rows, columns] = long.sell_price.to_numpy(np.float32)

    codes, labels = [], {}
    for name, column in zip(STATIC, ("item_id", "store_id", "dept_id", "cat_id", "state_id")):
        code, uniques = pd.factorize(sales[column], sort=True)
        codes.append(code)
        labels[name] = np.asarray(uniques, dtype=str)
    states = list(labels["state"])
    calendar_table = calendar_features(enriched)
    macro_columns = [c for c in macro.columns if c != "date"]
    panel = {
        "sales": target,
        "price": np.nan_to_num(price),
        "priced": ~np.isnan(price),
        "static": np.stack(codes, axis=1).astype(np.int32),
        "snap": np.stack([enriched[f"snap_{s}"].to_numpy(np.float32) for s in states]),
        "calendar": calendar_table.to_numpy(np.float32),
        "macro": enriched[macro_columns].to_numpy(np.float32),
        "calendar_names": np.asarray(calendar_table.columns, dtype=str),
        "macro_names": np.asarray(macro_columns, dtype=str),
        "dates": dates.strftime("%Y-%m-%d").to_numpy(dtype=str),
        **{f"labels_{k}": v for k, v in labels.items()},
    }
    np.savez(path(cfg, "processed") / "panel.npz", **panel)
    manifests = path(cfg, "artifacts") / "manifests"
    manifests.mkdir(exist_ok=True)
    pd.DataFrame(audits).to_csv(manifests / "merge_audit.csv", index=False)
    pd.DataFrame(availability).to_csv(manifests / "feature_availability.csv", index=False)
    return panel


def load_panel(cfg: dict) -> dict:
    with np.load(path(cfg, "processed") / "panel.npz") as stored:
        return {key: stored[key] for key in stored.files}
