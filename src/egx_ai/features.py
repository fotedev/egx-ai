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
    "ret_63d",
    "rsi_14",
    "macd_hist",
    "vol_20",
    "vol_60",
    "vol_ratio",
    "volume_ratio_20",
    "sma_50_ratio",
    "sma_200_ratio",
    "usd_ret_1d",
    "usd_ret_21d",
    "gold_ret_21d",
    "basket_rel_5d",
    "basket_rel_21d",
    "sector_excess_21d",
]

TARGET = "fwd_ret_5d"


def feature_columns(dataset: pd.DataFrame) -> list[str]:
    """Static FEATURES plus the dynamic sector one-hot columns.

    The prefix scan excludes FEATURES itself (sector_excess_21d starts with
    "sector_" but is a static column, not a one-hot)."""
    sector_cols = [c for c in dataset.columns if c.startswith("sector_") and c not in FEATURES]
    return FEATURES + sector_cols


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
    out["ret_63d"] = close.pct_change(63)
    out["rsi_14"] = rsi(close)
    out["macd_hist"] = macd_hist(close)
    out["vol_20"] = rets.rolling(20).std()
    out["vol_60"] = rets.rolling(60).std()
    out["vol_ratio"] = out["vol_20"] / out["vol_60"]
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


def add_cross_sectional_features(
    frames: dict[str, pd.DataFrame],
    sector_map: dict[str, list[str]],
) -> pd.DataFrame:
    """Add basket-relative returns, leave-one-out sector excess, and sector one-hots.

    Every input is backward-looking (returns up to t), so nothing leaks. Singleton
    sectors have no peers, so they fall back to the equal-weight basket as reference.
    """
    ticker_sector = {t: s for s, members in sector_map.items() for t in members}
    ret5 = pd.DataFrame({t: f["ret_5d"] for t, f in frames.items()})
    ret21 = pd.DataFrame({t: f["ret_21d"] for t, f in frames.items()})
    basket_5d, basket_21d = ret5.mean(axis=1), ret21.mean(axis=1)

    enriched = []
    for ticker, feats in frames.items():
        out = feats.copy()
        out["basket_rel_5d"] = out["ret_5d"] - basket_5d.reindex(out.index)
        out["basket_rel_21d"] = out["ret_21d"] - basket_21d.reindex(out.index)
        peers = [t for t in sector_map.get(ticker_sector.get(ticker, ""), []) if t != ticker and t in frames]
        peer_mean = ret21[peers].mean(axis=1).reindex(out.index) if peers else basket_21d.reindex(out.index)
        out["sector_excess_21d"] = out["ret_21d"] - peer_mean
        out["ticker"] = ticker
        enriched.append(out.reset_index(names="date"))

    dataset = pd.concat(enriched, ignore_index=True)
    for sector, members in sector_map.items():
        dataset[f"sector_{sector}"] = dataset["ticker"].isin(members).astype(float)
    return dataset


def build_dataset(settings: dict | None = None) -> pd.DataFrame:
    """Pooled (date, ticker) feature table across the whole universe; cached to Parquet."""
    settings = settings or load_settings()
    horizon = settings["model"]["horizon_days"]
    macro = settings["macro"]
    usd = load_series(macro["usd_ticker"])
    gold = load_series(macro["gold_ticker"])

    frames: dict[str, pd.DataFrame] = {}
    for ticker in settings["universe"]["equities"]:
        try:
            frame = load_cached_frame(ticker)
        except FileNotFoundError:
            LOGGER.warning("%s missing from cache; skipped.", ticker)
            continue
        frames[ticker] = build_ticker_features(frame["Close"], frame["Volume"], usd, gold, horizon)
    if not frames:
        raise FileNotFoundError("No cached price data. Run: uv run egx-ai pull-data")

    sector_map = settings["universe"].get("sectors") or {}
    dataset = add_cross_sectional_features(frames, sector_map)
    ensure_dirs()
    dataset.to_parquet(PROCESSED_DIR / "dataset.parquet")
    LOGGER.info("dataset: %d rows, %d tickers", len(dataset), dataset["ticker"].nunique())
    return dataset


def load_dataset(settings: dict | None = None) -> pd.DataFrame:
    path = PROCESSED_DIR / "dataset.parquet"
    if path.exists():
        cached = pd.read_parquet(path)
        required = set(FEATURES) | {"date", "ticker", TARGET}
        if required.issubset(cached.columns):
            return cached
        LOGGER.info(
            "cached dataset is stale (missing %s); rebuilding.",
            ", ".join(sorted(required - set(cached.columns))),
        )
    return build_dataset(settings)
