"""Egyptian T-bill yield source chain (investing.com accumulator -> constant fallback).

Real yields moved between hiking cycles and cuts, so the constant rate in
settings.yaml is only a last-resort fallback. The verified scrapeable source is
investing.com's public 3M historical table (~30 daily values per fetch), which
we accumulate into our own cache; the backtest uses the accumulated series only
when it covers (nearly) the whole test window, otherwise it falls back with a
clear warning — no silently mixed risk-free rates.
"""

from __future__ import annotations

import logging

import pandas as pd

from egx_ai.config import PRICES_DIR, ensure_dirs, load_settings
from egx_ai.data.investing import accumulate, atomic_parquet, fetch_investing_table

LOGGER = logging.getLogger(__name__)

# Plausible daily T-bill yield range (decimal annualized) — sanity gate so a
# mis-parsed table never poisons the cache.
MIN_RATE, MAX_RATE = 0.05, 0.60
MIN_COVERAGE = 0.9  # fraction of the backtest calendar the series must cover


def _cache_path(settings: dict):
    slug = settings["backtest"]["tbill_investing_slug"]
    return PRICES_DIR / f"tbill_{slug.replace('/', '_')}.parquet"


def fetch_tbill_investing(settings: dict) -> pd.Series | None:
    """Fetch the latest investing.com window and merge it into the cache."""
    settings = settings or load_settings()
    slug = settings["backtest"]["tbill_investing_slug"]
    fresh = fetch_investing_table(slug)
    if fresh is None:
        return None
    rates = fresh["price"] / 100.0  # percent per annum -> decimal
    in_range = (rates >= MIN_RATE) & (rates <= MAX_RATE)
    if not in_range.any():
        LOGGER.warning("investing.com %s: values outside sane T-bill range; not caching", slug)
        return None
    rates = rates[in_range]

    path = _cache_path(settings)
    existing = None
    if path.exists():
        existing = pd.read_parquet(path)["rate"]
    merged = accumulate(existing, rates.rename("rate").to_frame())
    ensure_dirs()
    atomic_parquet(merged, path)
    LOGGER.info(
        "tbill cache: %d daily values (%s -> %s)", len(merged), merged.index[0].date(), merged.index[-1].date()
    )
    return merged["rate"]


def load_tbill_daily(settings: dict, calendar: pd.DatetimeIndex) -> pd.Series | None:
    """Accumulated daily T-bill series on `calendar`, or None for fallback.

    Forward-fill only — dates before the first cached observation stay NaN and
    count against coverage, so a recent-only cache can never fake full history.
    Requires >= MIN_COVERAGE of the calendar so the Sharpe ratio never mixes
    historical and constant risk-free rates silently."""
    path = _cache_path(settings)
    if not path.exists():
        LOGGER.warning("No accumulated T-bill series; using the constant fallback rate.")
        return None
    cached = pd.read_parquet(path)["rate"]
    aligned = cached.reindex(cached.index.union(calendar)).ffill().reindex(calendar)
    coverage = float(aligned.notna().mean())
    if coverage < MIN_COVERAGE:
        LOGGER.warning(
            "T-bill series covers only %.0f%% of the backtest window; using the constant fallback rate "
            "(accumulating daily — the series grows with each pull-data run).",
            coverage * 100,
        )
        return None
    return aligned


def fetch_tbill_monthly(settings: dict) -> pd.Series | None:
    """Legacy name kept for CLI compatibility; now delegates to the investing source."""
    return fetch_tbill_investing(settings)
