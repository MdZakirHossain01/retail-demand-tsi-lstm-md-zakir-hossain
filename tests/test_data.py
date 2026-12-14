import json

import pandas as pd
import pytest

from retail_demand_forecasting.config import path
from retail_demand_forecasting.data import (
    backfill_vintage,
    load_calendar,
    load_prices,
    parse_vintage,
)


def test_dates_are_parsed_daily_without_timezone(project):
    calendar = load_calendar(project[0])
    assert calendar.date.dt.tz is None
    assert (calendar.date.diff().dropna() == pd.Timedelta(days=1)).all()


def test_duplicate_price_keys_are_rejected(project, tmp_path):
    cfg = dict(project[0], root=tmp_path)
    prices = load_prices(project[0])
    pd.concat([prices, prices.head(1)]).to_csv(path(cfg, "raw") / "sell_prices.csv", index=False)
    with pytest.raises(ValueError):
        load_prices(cfg)


def test_vintage_parser_drops_missing_values():
    frame = parse_vintage(b"observation_date,X_20150101\n2014-11-01,.\n2014-12-01,5.5\n",
                          "2015-01-01")
    assert frame.value.tolist() == [5.5]


def test_manifest_records_checksums(project):
    file = path(project[0], "artifacts") / "manifests" / "data_manifest.json"
    records = json.loads(file.read_text())
    assert len(records) == 8 and all(len(r["sha256"]) == 64 for r in records)


def test_backfill_keeps_only_released_months():
    first = pd.DataFrame({"vintage_date": "2014-10-13", "value": [1.0, 2.0],
                          "observation_date": ["2014-07-01", "2014-08-01"]})
    out = backfill_vintage(first, "2014-09-15", {"months": 2, "days": 14})
    assert list(out.observation_date) == ["2014-07-01"]
    assert set(out.vintage_date) == {"2014-09-15"} and set(out.reconstructed) == {1}
