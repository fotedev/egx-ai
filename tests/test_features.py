"""Feature math and the leakage guard (no network)."""

import numpy as np
import pandas as pd
import pytest

from egx_ai.features import TARGET, build_ticker_features, rsi


def _synthetic(n=300, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), index=idx)
    volume = pd.Series(rng.integers(1e5, 1e6, n), index=idx, dtype=float)
    usd = pd.Series(50 + np.cumsum(rng.normal(0, 0.05, n)), index=idx)
    gold = pd.Series(2000 + np.cumsum(rng.normal(0, 5, n)), index=idx)
    return close, volume, usd, gold


def test_rsi_bounded():
    close, *_ = _synthetic()
    r = rsi(close).dropna()
    assert ((r >= 0) & (r <= 100)).all()


def test_target_uses_future_close():
    close, volume, usd, gold = _synthetic()
    feats = build_ticker_features(close, volume, usd, gold, horizon=5)
    t = close.index[100]
    expected = close.iloc[105] / close.iloc[100] - 1
    assert feats.loc[t, TARGET] == pytest.approx(expected)


def test_leakage_guard():
    """Changing strictly-future prices must not change earlier feature rows."""
    close, volume, usd, gold = _synthetic()
    feats_a = build_ticker_features(close, volume, usd, gold, horizon=5).drop(columns=[TARGET])

    close_tampered = close.copy()
    close_tampered.iloc[200:] *= 3.0
    feats_b = build_ticker_features(close_tampered, volume, usd, gold, horizon=5).drop(columns=[TARGET])

    pd.testing.assert_frame_equal(feats_a.iloc[:150], feats_b.iloc[:150])
