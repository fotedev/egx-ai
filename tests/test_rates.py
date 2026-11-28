"""Monthly-to-daily T-bill expansion and the variable-rf Sharpe path (no network)."""

import numpy as np
import pandas as pd
import pytest

from egx_ai.backtest import compute_metrics
from egx_ai.data.rates import monthly_to_daily


def test_monthly_to_daily_step_expansion():
    monthly = pd.Series(
        [20.0, 24.0], index=pd.DatetimeIndex(["2026-01-01", "2026-03-01"]), name="tbill_rate"
    )
    calendar = pd.bdate_range("2026-01-01", "2026-03-31")
    daily = monthly_to_daily(monthly, calendar)
    assert daily.loc["2026-01-01"] == pytest.approx(0.20)
    assert daily.loc["2026-02-25"] == pytest.approx(0.20)  # forward-filled from January
    assert daily.loc["2026-03-02"] == pytest.approx(0.24)  # March observation takes over


def test_monthly_to_daily_backfills_leading_dates():
    monthly = pd.Series([20.0], index=pd.DatetimeIndex(["2026-02-01"]), name="tbill_rate")
    calendar = pd.bdate_range("2026-01-01", "2026-02-28")
    daily = monthly_to_daily(monthly, calendar)
    assert daily.notna().all()  # leading dates backfill from the first observation
    assert daily.iloc[0] == pytest.approx(0.20)


def test_compute_metrics_constant_rf_matches_constant_curve():
    """A flat rf curve must reproduce the constant-rate Sharpe exactly."""
    idx = pd.bdate_range("2024-01-01", periods=300)
    curve = pd.Series(1.001 ** np.arange(300), index=idx)
    flat_rf = pd.Series(0.22, index=idx)
    metrics_constant = compute_metrics(curve, tbill_rate=0.22)
    metrics_curve = compute_metrics(curve, tbill_rate=0.22, rf_curve=flat_rf)
    assert metrics_curve["sharpe"] == pytest.approx(metrics_constant["sharpe"], abs=1e-9)


def test_compute_metrics_higher_rf_lowers_sharpe():
    idx = pd.bdate_range("2024-01-01", periods=300)
    curve = pd.Series(1.001 ** np.arange(300), index=idx)
    low = compute_metrics(curve, tbill_rate=0.10)
    high = compute_metrics(curve, tbill_rate=0.30)
    assert high["sharpe"] < low["sharpe"]
