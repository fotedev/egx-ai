"""Rates source-chain tests: coverage gate and variable-rf Sharpe (no network)."""

import numpy as np
import pandas as pd
import pytest

import egx_ai.data.rates as rates
from egx_ai.backtest import compute_metrics

SETTINGS = {"backtest": {"tbill_investing_slug": "rates-bonds/egypt-3-month-bond-yield"}}


def _write_cache(tmp_path, series: pd.Series):
    series.rename("rate").to_frame().to_parquet(tmp_path / "tbill_rates-bonds_egypt-3-month-bond-yield.parquet")
    monkey_target = tmp_path
    return monkey_target


def test_load_tbill_daily_requires_full_coverage(tmp_path, monkeypatch):
    """A cache covering most of the window is used; a partial one falls back."""
    monkeypatch.setattr(rates, "PRICES_DIR", tmp_path)
    calendar = pd.bdate_range("2026-01-01", periods=250)
    full = pd.Series(0.25, index=pd.DatetimeIndex([calendar[0], calendar[-1]]))
    _write_cache(tmp_path, full)
    loaded = rates.load_tbill_daily(SETTINGS, calendar)
    assert loaded is not None
    assert loaded.notna().all()

    partial = pd.Series(0.25, index=pd.DatetimeIndex([calendar[-5]]))  # covers ~2% of window
    _write_cache(tmp_path, partial)
    assert rates.load_tbill_daily(SETTINGS, calendar) is None


def test_load_tbill_daily_missing_cache_is_none(tmp_path, monkeypatch):
    monkeypatch.setattr(rates, "PRICES_DIR", tmp_path)
    calendar = pd.bdate_range("2026-01-01", periods=30)
    assert rates.load_tbill_daily(SETTINGS, calendar) is None


def test_fetch_tbill_investing_sanitizes_range(tmp_path, monkeypatch):
    """Values outside the sane T-bill range are dropped before caching."""
    monkeypatch.setattr(rates, "PRICES_DIR", tmp_path)
    fresh = pd.DataFrame(
        {"price": [24.907, 24.896]}, index=pd.DatetimeIndex(["2026-11-26", "2026-11-25"])
    )
    monkeypatch.setattr(rates, "fetch_investing_table", lambda slug: fresh)
    result = rates.fetch_tbill_investing(SETTINGS)
    assert result is not None
    assert result.loc["2026-11-26"] == pytest.approx(0.24907)

    absurd = pd.DataFrame({"price": [999.0]}, index=pd.DatetimeIndex(["2026-11-27"]))
    monkeypatch.setattr(rates, "fetch_investing_table", lambda slug: absurd)
    assert rates.fetch_tbill_investing(SETTINGS) is None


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
