"""Offline end to end: validate, train every model, report, evaluate, serve a page."""

import json

import numpy as np
import pytest

import app
from retail_demand_forecasting import cli
from retail_demand_forecasting.config import path
from retail_demand_forecasting.train import forecast_lstm, load_lstm


@pytest.fixture(scope="module")
def finished(project):
    cfg, panel = project
    cli.validate(cfg, None)
    cli.experiments(cfg, None)
    cli.report(cfg, None)
    return cfg, panel


def test_every_table_and_figure_is_written(finished):
    cfg = finished[0]
    tables = sorted(p.name[:8] for p in path(cfg, "tables").glob("table_*.csv"))
    assert tables == [f"table_{i:02d}" for i in range(1, 15)]
    figures = list(path(cfg, "figures").glob("*.png"))
    assert len(figures) == 14
    for figure in figures:
        info = json.loads(figure.with_suffix(".json").read_text())
        assert {"dataset_versions", "cutoff_date", "horizon_days", "model", "seed"} <= set(info)


def test_checkpoint_reload_reproduces_the_saved_forecast(finished):
    cfg, panel = finished
    model, store, split = load_lstm(cfg, panel, "macro", 2, 42, "cpu")
    again = np.clip(forecast_lstm(model, store, split["test"], len(panel["sales"])), 0, None)
    with np.load(path(cfg, "artifacts") / "predictions" / "lstm__macro__fold2__seed42.npz") as f:
        assert np.allclose(again, f["test"], atol=1e-3)


def test_evaluate_and_rerun_skip(finished, capsys):
    cfg = finished[0]
    cli.evaluate(cfg, type("Args", (), {"model": "lstm"}))
    assert "rmse=" in capsys.readouterr().out
    cli.experiments(cfg, None)
    assert "skip" in capsys.readouterr().out


def test_demo_page(finished):
    panel = finished[1]
    series = app.find_series(panel, "FOODS_1_001", "TX_1")
    days = np.array([100, 101])
    html = app.page(app.table(panel, np.ones((8, 2)), days, series), "<x>", "TX_1")
    assert "<x>" not in html and "1.00" in html
    with pytest.raises(KeyError):
        app.find_series(panel, "nope", "TX_1")
