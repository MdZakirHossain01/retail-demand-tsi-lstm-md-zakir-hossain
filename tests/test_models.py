import numpy as np
import torch

from retail_demand_forecasting.baselines import Tabular, make_tabular_model, naive
from retail_demand_forecasting.lstm_model import DemandLSTM, SequenceStore


def test_lstm_forward_shape():
    assert DemandLSTM(5, (8, 4))(torch.zeros(3, 28, 5)).shape == (3, 1)


def test_scalers_ignore_non_training_days(project):
    cfg, panel = project
    train = np.arange(28, 80)
    first = SequenceStore(panel, cfg["features"], "macro", train, 28, "cpu")
    altered = dict(panel, sales=panel["sales"].copy(), macro=panel["macro"].copy())
    altered["sales"][:, 80:] *= 50
    altered["macro"][80:] += 999
    second = SequenceStore(altered, cfg["features"], "macro", train, 28, "cpu")
    assert first.input_scale == second.input_scale
    assert first.target_scale == second.target_scale
    assert torch.equal(first.shared[:80], second.shared[:80])


def test_window_holds_nothing_observed_on_the_target_day(project):
    cfg, panel = project
    train = np.arange(28, 80)
    series, day = torch.tensor([0, 1]), torch.tensor([90, 90])
    before = SequenceStore(panel, cfg["features"], "macro", train, 28, "cpu")
    altered = dict(panel, sales=panel["sales"].copy())
    altered["sales"][:, 90:] += 500
    after = SequenceStore(altered, cfg["features"], "macro", train, 28, "cpu")
    assert torch.equal(before.batch(series, day)[0], after.batch(series, day)[0])


def test_baselines_predict_one_value_per_row(project):
    cfg, panel = project
    builder = Tabular(panel, cfg["features"])
    x, names = builder.build(np.arange(8).repeat(20), np.tile(np.arange(40, 60), 8), "no_macro")
    y = panel["sales"][np.arange(8).repeat(20), np.tile(np.arange(40, 60), 8)]
    for name in ("lasso", "lightgbm", "random_forest"):
        model = make_tabular_model(name, cfg["models"], 0).fit(x, y, x, y, names)
        assert model.predict(x[:7]).shape == (7,)
    assert naive(panel, np.arange(100, 105), "seasonal_naive").shape == (8, 5)
