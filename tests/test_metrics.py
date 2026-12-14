import numpy as np
import pytest

from retail_demand_forecasting.evaluate import metrics


def test_hand_computed_values():
    out = metrics(np.array([0, 2, 4]), np.array([1, 2, 2]))
    assert out["rmse"] == pytest.approx(np.sqrt(5 / 3))
    assert out["mae"] == pytest.approx(1.0)
    assert out["mape"] == pytest.approx(25.0) and out["mape_rows"] == 2
    assert out["smape"] == pytest.approx((2 + 0 + 2 / 3) / 3 * 100)
    assert out["wape"] == pytest.approx(50.0)
    assert out["bias"] == pytest.approx(-1 / 3)
    assert out["r2"] == pytest.approx(1 - 5 / 8)


def test_all_zero_actuals_leave_ratios_undefined():
    out = metrics(np.zeros(3), np.zeros(3))
    assert np.isnan(out["mape"]) and np.isnan(out["wape"]) and out["rmse"] == 0


def test_length_mismatch():
    with pytest.raises(ValueError):
        metrics(np.zeros(2), np.zeros(3))
