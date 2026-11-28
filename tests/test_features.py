"""Feature math and the leakage guard (no network)."""

import numpy as np
import pandas as pd
import pytest

from egx_ai.features import TARGET, add_cross_sectional_features, build_ticker_features, rsi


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


def _two_ticker_frames(n=300, seed=11):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n)
    usd = pd.Series(50 + np.cumsum(rng.normal(0, 0.05, n)), index=idx)
    gold = pd.Series(2000 + np.cumsum(rng.normal(0, 5, n)), index=idx)
    frames = {}
    for ticker, base in (("A.CA", 100.0), ("B.CA", 50.0)):
        close = pd.Series(base * np.exp(np.cumsum(rng.normal(0, 0.01, n))), index=idx)
        volume = pd.Series(rng.integers(1e5, 1e6, n), index=idx, dtype=float)
        feats = build_ticker_features(close, volume, usd, gold, horizon=5)
        feats["ticker"] = ticker
        frames[ticker] = feats
    return frames


def test_sector_excess_and_basket_math():
    """With one 2-member sector, each ticker's sector excess is its own 21d
    return minus the other's; basket-relative is return minus the 2-stock mean."""
    frames = _two_ticker_frames()
    dataset = add_cross_sectional_features(frames, {"tech": ["A.CA", "B.CA"]})

    a = dataset[dataset["ticker"] == "A.CA"].set_index("date")
    b = dataset[dataset["ticker"] == "B.CA"].set_index("date")

    expected_sector = frames["A.CA"]["ret_21d"] - frames["B.CA"]["ret_21d"]
    pd.testing.assert_series_equal(
        a["sector_excess_21d"], expected_sector, check_names=False, check_freq=False
    )

    basket5 = (frames["A.CA"]["ret_5d"] + frames["B.CA"]["ret_5d"]) / 2
    pd.testing.assert_series_equal(
        a["basket_rel_5d"], frames["A.CA"]["ret_5d"] - basket5, check_names=False, check_freq=False
    )

    assert (dataset["sector_tech"] == 1.0).all()


def test_singleton_sector_falls_back_to_basket():
    """A one-member sector has no peers: sector excess equals basket-relative 21d."""
    frames = _two_ticker_frames()
    dataset = add_cross_sectional_features(frames, {"solo": ["A.CA"], "other": ["B.CA"]})

    a = dataset[dataset["ticker"] == "A.CA"].set_index("date")
    pd.testing.assert_series_equal(
        a["sector_excess_21d"], a["basket_rel_21d"], check_names=False, check_freq=False
    )
    assert (a["sector_solo"] == 1.0).all()
    assert (dataset[dataset["ticker"] == "B.CA"]["sector_solo"] == 0.0).all()


def test_cross_sectional_leakage_guard():
    """Tampering one ticker's strictly-future prices must not change either
    ticker's cross-sectional features at earlier dates."""
    frames_a = _two_ticker_frames()
    dataset_a = add_cross_sectional_features(frames_a, {"tech": ["A.CA", "B.CA"]}).set_index("date")

    frames_b = dict(frames_a)
    tampered = frames_b["B.CA"].copy()
    ret_cols = [c for c in tampered.columns if c.startswith("ret_") or c == TARGET]
    tampered.loc[tampered.index[200:], ret_cols] *= 3.0  # simulate future-price tampering
    frames_b["B.CA"] = tampered
    dataset_b = add_cross_sectional_features(frames_b, {"tech": ["A.CA", "B.CA"]}).set_index("date")

    xs_cols = ["basket_rel_5d", "basket_rel_21d", "sector_excess_21d"]
    early_a = dataset_a.iloc[:150][xs_cols]
    early_b = dataset_b.iloc[:150][xs_cols]
    pd.testing.assert_frame_equal(early_a, early_b)
