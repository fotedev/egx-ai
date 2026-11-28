"""Historical Egyptian T-bill yields from FRED (keyless CSV endpoint).

The constant rate in settings.yaml is only a fallback: real yields moved
between hiking cycles and cuts, so Sharpe ratios and the T-bills benchmark
use the historical curve when it is available.
"""

from __future__ import annotations

import logging

import pandas as pd
import requests

from egx_ai.config import PRICES_DIR, ensure_dirs, load_settings

LOGGER = logging.getLogger(__name__)

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"


def _cached_path(series_id: str):
    return PRICES_DIR / f"tbill_{series_id.lower()}.parquet"


def fetch_tbill_monthly(settings: dict) -> pd.Series | None:
    """Download the monthly T-bill series (percent per annum) and cache it."""
    series_id = settings["backtest"]["tbill_fred_series"]
    try:
        response = requests.get(FRED_CSV_URL.format(series_id=series_id), timeout=30)
        response.raise_for_status()
    except Exception as exc:
        LOGGER.warning("FRED download failed for %s (%s)", series_id, exc)
        return None
    try:
        frame = pd.read_csv(pd.io.common.BytesIO(response.content))
        date_col = frame.columns[0]  # "observation_date"
        value_col = frame.columns[1]  # series id or "value"
        series = pd.Series(
            pd.to_numeric(frame[value_col], errors="coerce").values,
            index=pd.to_datetime(frame[date_col]),
            name="tbill_rate",
        ).dropna()
    except Exception as exc:
        LOGGER.warning("FRED CSV parse failed for %s (%s)", series_id, exc)
        return None
    if series.empty:
        LOGGER.warning("FRED series %s came back empty", series_id)
        return None
    ensure_dirs()
    tmp = _cached_path(series_id).with_suffix(".tmp.parquet")
    series.to_frame().to_parquet(tmp)
    tmp.replace(_cached_path(series_id))
    LOGGER.info("FRED %s: %d monthly observations (%s -> %s)", series_id, len(series), series.index[0].date(), series.index[-1].date())
    return series


def load_tbill_monthly(settings: dict) -> pd.Series | None:
    path = _cached_path(settings["backtest"]["tbill_fred_series"])
    if not path.exists():
        return fetch_tbill_monthly(settings)
    cached = pd.read_parquet(path)["tbill_rate"]
    return cached if not cached.empty else None


def monthly_to_daily(monthly: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """Expand monthly annualized rates to a daily step series on the calendar.

    Leading calendar dates (before the first observation) backfill from it."""
    aligned = monthly.reindex(monthly.index.union(calendar)).ffill().bfill().reindex(calendar)
    return aligned / 100.0  # percent per annum -> decimal


def load_tbill_daily(settings: dict, calendar: pd.DatetimeIndex) -> pd.Series | None:
    """Daily historical T-bill rate series on the given calendar, or None."""
    monthly = load_tbill_monthly(settings)
    if monthly is None:
        return None
    return monthly_to_daily(monthly, calendar)
