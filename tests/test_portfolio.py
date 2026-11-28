"""Universe-filter tests for the Shariah mode (pure functions + one monkeypatched build_weights)."""

import numpy as np
import pandas as pd
import pytest

import egx_ai.portfolio as portfolio
from egx_ai.portfolio import build_weights, filter_universe


def _settings():
    return {"shariah": {"compliant": ["A.CA", "B.CA"]}}


def test_filter_universe_no_shariah():
    expected = pd.Series({"A.CA": 0.01, "B.CA": 0.02, "C.CA": 0.03})
    filtered = filter_universe(expected, _settings(), shariah=False)
    assert list(filtered.index) == ["A.CA", "B.CA", "C.CA"]


def test_filter_universe_shariah():
    expected = pd.Series({"A.CA": 0.01, "B.CA": 0.02, "C.CA": 0.03})
    filtered = filter_universe(expected, _settings(), shariah=True)
    assert list(filtered.index) == ["A.CA", "B.CA"]
    assert filtered.sum() == pytest.approx(0.03)


def test_filter_universe_empty_list_is_noop():
    expected = pd.Series({"A.CA": 0.01, "B.CA": 0.02})
    filtered = filter_universe(expected, {"shariah": {"compliant": []}}, shariah=True)
    assert list(filtered.index) == ["A.CA", "B.CA"]


def test_filter_universe_too_few_names_raises():
    expected = pd.Series({"A.CA": 0.01, "X.CA": 0.02})
    with pytest.raises(ValueError):
        filter_universe(expected, _settings(), shariah=True)


def test_build_weights_never_escapes_signal_universe(monkeypatch):
    """Regression: build_weights must only weight tickers present in the signal
    universe — a filtered (Shariah) input must not gain market-prior weights for
    excluded names. Regression found 2026-11-28: the cov matrix used the full
    cached universe while views were filtered."""
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2024-01-01", periods=300)
    matrix = pd.DataFrame(
        {t: 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx)))) for t in ("A.CA", "B.CA", "C.CA")},
        index=idx,
    )
    monkeypatch.setattr(portfolio, "load_close_matrix", lambda settings=None: matrix)
    settings = {
        "portfolio": {"max_weight": 0.45, "cov_window_days": 252},
        "shariah": {"compliant": ["A.CA", "B.CA"]},
    }
    # The caller (filter_universe) has already dropped C.CA from the signals —
    # C.CA must not reappear via the price-matrix covariance.
    expected = pd.Series({"A.CA": 0.01, "B.CA": -0.005})
    weights = build_weights(expected, idx[-1], settings)
    assert set(weights) <= {"A.CA", "B.CA"}
    assert sum(weights.values()) == pytest.approx(1.0)
