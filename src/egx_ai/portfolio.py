"""OR layer: Black-Litterman portfolio construction on a Ledoit-Wolf shrunk covariance.

Model expected 5-day returns enter Black-Litterman as absolute views on top of
an equal-weight market prior; a hard per-stock weight cap guards against the
classic Markowitz blow-up. Fallback chain: BL/max-Sharpe -> HRP (capped) ->
capped equal weights.
"""

from __future__ import annotations

import logging

import pandas as pd
from pypfopt import EfficientFrontier, risk_models
from pypfopt.black_litterman import (
    BlackLittermanModel,
    market_implied_prior_returns,
    market_implied_risk_aversion,
)
from pypfopt.hierarchical_portfolio import HRPOpt

from egx_ai.data.prices import load_close_matrix

LOGGER = logging.getLogger(__name__)

ANNUALIZATION_DAYS = 252


def cap_weights(weights: pd.Series, max_weight: float) -> pd.Series:
    """Iteratively clip weights at max_weight and redistribute the excess
    proportionally to each asset's remaining headroom (mass-preserving)."""
    out = weights.astype(float).copy()
    for _ in range(len(out) + 1):
        over = out > max_weight + 1e-12
        if not over.any():
            break
        excess = (out[over] - max_weight).sum()
        out[over] = max_weight
        under = out < max_weight - 1e-12
        headroom = (max_weight - out[under])
        if headroom.sum() <= 0:
            break  # cap infeasible for this asset count; leave the clipped result
        out[under] += excess * headroom / headroom.sum()
    return out


def capped_equal_weights(tickers: list[str], max_weight: float) -> dict[str, float]:
    weights = cap_weights(pd.Series(1.0, index=tickers) / len(tickers), max_weight)
    return (weights / weights.sum()).to_dict()


def _annualize(expected_5d: pd.Series) -> pd.Series:
    """Scale 5-day expected returns to an annual horizon for the BL views.

    Linear (arithmetic) scaling: geometric annualization of weekly returns
    explodes for moderate values ((1+r)^50.4) and makes max-Sharpe infeasible.
    Views are sanity-clipped to +/-20% weekly, +/-100% annualized.
    """
    weekly = expected_5d.clip(lower=-0.2, upper=0.2)
    annual = weekly * (ANNUALIZATION_DAYS / 5)
    return annual.clip(lower=-1.0, upper=1.0)


def _black_litterman(hist: pd.DataFrame, views: pd.Series, max_weight: float) -> dict[str, float]:
    cov = risk_models.CovarianceShrinkage(hist).ledoit_wolf()
    # The equal-weight basket of the universe stands in for the "market" portfolio.
    delta = market_implied_risk_aversion(hist.mean(axis=1))
    market = pd.Series(1.0, index=cov.index) / len(cov.index)
    prior = market_implied_prior_returns(market, delta, cov)
    bl = BlackLittermanModel(cov, pi=prior, absolute_views=views.to_dict())
    ef = EfficientFrontier(bl.bl_returns(), cov, weight_bounds=(0.0, max_weight))
    ef.max_sharpe()
    return ef.clean_weights()


def _hrp(hist: pd.DataFrame, max_weight: float) -> dict[str, float] | None:
    cov = risk_models.CovarianceShrinkage(hist).ledoit_wolf()
    hrp = HRPOpt(cov_matrix=cov)
    hrp.optimize()
    raw = pd.Series(hrp.clean_weights()).reindex(cov.index).fillna(0.0)
    if raw.abs().sum() == 0:
        return None
    capped = cap_weights(raw.clip(lower=0.0), max_weight)
    if capped.sum() <= 0:
        return None
    return (capped / capped.sum()).to_dict()


def filter_universe(expected_5d: pd.Series, settings: dict, shariah: bool = False) -> pd.Series:
    """Restrict the tradable universe (Shariah-compliant names when requested)."""
    if not shariah:
        return expected_5d
    compliant = settings.get("shariah", {}).get("compliant") or []
    if not compliant:
        LOGGER.warning("shariah.compliant list is empty; no filter applied.")
        return expected_5d
    filtered = expected_5d[expected_5d.index.isin(compliant)]
    if len(filtered) < 2:
        raise ValueError(
            "Too few Shariah-compliant names with signals; check shariah.compliant in settings.yaml."
        )
    return filtered


def build_weights(expected_5d: pd.Series, asof: pd.Timestamp, settings: dict) -> dict[str, float]:
    max_weight = settings["portfolio"]["max_weight"]
    window = settings["portfolio"]["cov_window_days"]
    matrix = load_close_matrix(settings)
    hist = matrix.loc[matrix.index <= pd.Timestamp(asof)].tail(window)

    tickers = [t for t in expected_5d.index if t in hist.columns and hist[t].notna().all()]
    if len(tickers) < 2:
        LOGGER.warning("Too few usable tickers; falling back to capped equal weights.")
        return capped_equal_weights(list(expected_5d.index), max_weight)
    hist = hist[tickers]  # optimize ONLY over the signal universe (e.g. Shariah filter)

    # A cap below 1/len(tickers) is infeasible; relax it rather than fail.
    effective_cap = max_weight if len(tickers) >= 1.0 / max_weight else 1.0
    views = _annualize(expected_5d[tickers])

    try:
        return _black_litterman(hist, views, effective_cap)
    except Exception as exc:
        LOGGER.warning("Black-Litterman failed (%s); trying HRP.", exc)
    try:
        hrp = _hrp(hist, effective_cap)
        if hrp:
            return hrp
    except Exception as exc:
        LOGGER.warning("HRP failed (%s); using capped equal weights.", exc)
    return capped_equal_weights(tickers, effective_cap)
