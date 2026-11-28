"""Pure-math tests for the backtest and OR helpers (no network, no IO)."""

import numpy as np
import pandas as pd
import pytest

from egx_ai.backtest import compute_metrics, turnover_cost
from egx_ai.portfolio import cap_weights, capped_equal_weights


def test_turnover_cost_initial_rebalance():
    assert turnover_cost({}, {"A": 1.0}, 0.0035) == pytest.approx(0.0035)


def test_turnover_cost_partial_swap():
    assert turnover_cost({"A": 0.5, "B": 0.5}, {"A": 0.5, "C": 0.5}, 0.01) == pytest.approx(0.01)


def test_cap_weights_respects_cap_and_mass():
    weights = cap_weights(pd.Series([0.4, 0.2, 0.15, 0.15, 0.1], index=list("ABCDE")), 0.25)
    assert (weights <= 0.25 + 1e-9).all()
    assert weights.sum() == pytest.approx(1.0)


def test_capped_equal_weights():
    weights = capped_equal_weights(list("ABCDE"), 0.25)
    assert set(weights) == set("ABCDE")
    assert all(abs(w - 0.2) < 1e-9 for w in weights.values())
    assert sum(weights.values()) == pytest.approx(1.0)


def test_metrics_on_monotonic_growth():
    idx = pd.bdate_range("2024-01-01", periods=300)
    curve = pd.Series(1.001 ** np.arange(300), index=idx)
    metrics = compute_metrics(curve, tbill_rate=0.10)
    assert metrics["max_drawdown"] == pytest.approx(0.0, abs=1e-9)
    assert 0.2 < metrics["cagr"] < 0.35
    assert metrics["sharpe"] > 0
