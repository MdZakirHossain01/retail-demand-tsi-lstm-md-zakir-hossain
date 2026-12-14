import pandas as pd
import pytest

from retail_demand_forecasting.data import load_calendar, load_prices, load_sales
from retail_demand_forecasting.merge_sources import (
    ID_COLUMNS,
    merge_calendar_macro,
    merge_store,
)


def inputs(cfg):
    calendar, sales, prices = load_calendar(cfg), load_sales(cfg), load_prices(cfg)
    one = sales[sales.store_id == "CA_1"]
    return one[ID_COLUMNS + list(calendar.d)], calendar, prices[prices.store_id == "CA_1"]


def test_merge_keeps_the_row_count(project):
    sales, calendar, prices = inputs(project[0])
    long, audit = merge_store(sales, calendar, prices)
    assert len(long) == len(sales) * len(calendar) == audit["rows_after"]
    assert audit["duplicate_keys"] == 0 and audit["rows_without_price"] == 0


def test_duplicate_price_would_be_refused(project):
    sales, calendar, prices = inputs(project[0])
    with pytest.raises(pd.errors.MergeError):
        merge_store(sales, calendar, pd.concat([prices, prices.head(1)]))


def test_missing_price_is_counted(project):
    sales, calendar, prices = inputs(project[0])
    _, audit = merge_store(sales, calendar, prices.iloc[1:])
    assert audit["rows_without_price"] > 0


def test_macro_join_refuses_duplicate_dates(project):
    calendar = load_calendar(project[0])
    macro = pd.DataFrame({"date": calendar.date, "tsi": 1.0})
    with pytest.raises(pd.errors.MergeError):
        merge_calendar_macro(calendar, pd.concat([macro, macro.head(1)]))
