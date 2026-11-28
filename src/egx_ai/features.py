"""Backward-looking tabular features and the forward-return target.

Every feature uses only information available at the close of day t (a decision
made at the close may use that close). The target is the forward N-day return
via shift(-horizon) and must never be fed back as a feature.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from egx_ai.config import PROCESSED_DIR, ensure_dirs, load_settings
from egx_ai.data.prices import load_cached_frame, load_series

LOGGER = logging.getLogger(__name__)

FEATURES = [
    "ret_1d",
    "ret_5d",
    "ret_21d",
    "rsi_14",
    "macd_hist",
    "vol_20",
    "vol_60",
    "volume_ratio_20",
    "sma_50_ratio",
    "sma_200_ratio",
    "usd_ret_1d",
    "usd_ret_21d",
    "gold_ret_21d",
]

TARGET = "fwd_ret_5d"


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def macd_hist(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    line = close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()
    return line - line.ewm(span=signal, adjust=False).mean()


def build_ticker_features(
    close: pd.Series,
    volume: pd.Series,
    usd: pd.Series,
    gold: pd.Series,
    horizon: int,
) -> pd.DataFrame:
    out = pd.DataFrame(index=close.index)
    rets = close.pct_change()

    out["ret_1d"] = rets
    out["ret_5d"] = close.pct_change(5)
    out["ret_21d"] = close.pct_change(21)
    out["rsi_14"] = rsi(close)
    out["macd_hist"] = macd_hist(close)
    out["vol_20"] = rets.rolling(20).std()
    out["vol_60"] = rets.rolling(60).std()
    out["volume_ratio_20"] = volume / volume.rolling(20).mean()
    out["sma_50_ratio"] = close / close.rolling(50).mean() - 1
    out["sma_200_ratio"] = close / close.rolling(200).mean() - 1

    usd = usd.reindex(close.index).ffill()
    out["usd_ret_1d"] = usd.pct_change()
    out["usd_ret_21d"] = usd.pct_change(21)
    gold = gold.reindex(close.index).ffill()
    out["gold_ret_21d"] = gold.pct_change(21)

    out[TARGET] = close.shift(-horizon) / close - 1
    return out


def build_dataset(settings: dict | None = None) -> pd.DataFrame:
    """Pooled (date, ticker) feature table across the whole universe; cached to Parquet."""
    settings = settings or load_settings()
    horizon = settings["model"]["horizon_days"]
    macro = settings["macro"]
    usd = load_series(macro["usd_ticker"])
    gold = load_series(macro["gold_ticker"])

    frames = []
    for ticker in settings["universe"]["equities"]:
        try:
            frame = load_cached_frame(ticker)
        except FileNotFoundError:
            LOGGER.warning("%s missing from cache; skipped.", ticker)
            continue
        feats = build_ticker_features(frame["Close"], frame["Volume"], usd, gold, horizon)
        feats["ticker"] = ticker
        frames.append(feats.reset_index(names="date"))
    if not frames:
        raise FileNotFoundError("No cached price data. Run: uv run egx-ai pull-data")

    dataset = pd.concat(frames, ignore_index=True)
    ensure_dirs()
    dataset.to_parquet(PROCESSED_DIR / "dataset.parquet")
    LOGGER.info("dataset: %d rows, %d tickers", len(dataset), dataset["ticker"].nunique())
    return dataset


def load_dataset(settings: dict | None = None) -> pd.DataFrame:
    path = PROCESSED_DIR / "dataset.parquet"
    if not path.exists():
        return build_dataset(settings)
    return pd.read_parquet(path)
