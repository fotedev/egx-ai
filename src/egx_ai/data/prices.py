"""Download and cache EGX equity and macro price history from Yahoo Finance.

One Parquet file per ticker under data/prices/ (gitignored cache). The loader
helpers rebuild aligned close-price matrices for the model and backtest layers.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd
import yfinance as yf

from egx_ai.config import PRICES_DIR, ensure_dirs, load_settings

LOGGER = logging.getLogger(__name__)


def _safe_name(ticker: str) -> str:
    return ticker.replace(".", "_").replace("=", "_").replace("^", "_")


def _cached_path(ticker: str) -> Path:
    return PRICES_DIR / f"{_safe_name(ticker)}.parquet"


def _atomic_write_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Write to a temp file then replace, so concurrent readers never see a torn file."""
    tmp = path.with_suffix(".tmp.parquet")
    frame.to_parquet(tmp)
    os.replace(tmp, path)


def _history(ticker: str, years: int) -> pd.DataFrame | None:
    end = pd.Timestamp.today().normalize()
    start = end - pd.DateOffset(years=years)
    try:
        frame = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
    except Exception as exc:  # network/Yahoo quirks must not abort the whole pull
        LOGGER.warning("%s: download failed (%s)", ticker, exc)
        return None
    if frame is None or frame.empty:
        LOGGER.warning("%s: no rows returned", ticker)
        return None
    frame.index = pd.DatetimeIndex(frame.index).tz_localize(None)
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    return frame


def _ensure_fx_direction(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize the FX quote to USD/EGP (Yahoo occasionally serves EGP/USD ~ 0.02)."""
    if frame["Close"].median() < 5:
        frame = frame.copy()
        for col in ("Open", "High", "Low", "Close"):
            if col in frame.columns:
                frame[col] = 1.0 / frame[col]
        LOGGER.info("FX quote was inverted (EGP/USD); normalized to USD/EGP.")
    return frame


def pull_prices(years: int | None = None) -> dict[str, pd.DataFrame]:
    """Download every configured series, cache as Parquet, and report coverage."""
    settings = load_settings()
    years = years or settings.get("history_years", 5)
    ensure_dirs()

    macro = settings["macro"]
    tickers = list(settings["universe"]["equities"]) + [
        macro["usd_ticker"],
        macro["gold_ticker"],
        macro["benchmark_ticker"],
    ]
    unique = list(dict.fromkeys(tickers))

    frames: dict[str, pd.DataFrame] = {}
    for ticker in unique:
        frame = _history(ticker, years)
        if frame is None:
            continue
        if ticker == macro["usd_ticker"]:
            frame = _ensure_fx_direction(frame)
        _atomic_write_parquet(frame, _cached_path(ticker))
        frames[ticker] = frame
        span_years = (frame.index[-1] - frame.index[0]).days / 365.0
        LOGGER.info("%s: %d rows, %.1f years coverage", ticker, len(frame), span_years)

    missing = [t for t in unique if t not in frames]
    if missing:
        LOGGER.warning("No data for: %s", ", ".join(missing))
    return frames


def load_cached_frame(ticker: str) -> pd.DataFrame:
    path = _cached_path(ticker)
    if not path.exists():
        raise FileNotFoundError(f"No cached data for {ticker!r}; run: uv run egx-ai pull-data")
    return pd.read_parquet(path)


def load_series(ticker: str) -> pd.Series:
    return load_cached_frame(ticker)["Close"].rename(ticker)


def load_close_matrix(settings: dict | None = None) -> pd.DataFrame:
    """Equities' adjusted close aligned on the union calendar, forward-filled up to 5 days."""
    settings = settings or load_settings()
    series: list[pd.Series] = []
    for ticker in settings["universe"]["equities"]:
        try:
            series.append(load_series(ticker))
        except FileNotFoundError:
            LOGGER.warning("%s missing from cache; excluded.", ticker)
    if not series:
        raise FileNotFoundError("No cached price data. Run: uv run egx-ai pull-data")
    matrix = pd.concat(series, axis=1).sort_index()
    return matrix.ffill(limit=5).dropna(how="all")
