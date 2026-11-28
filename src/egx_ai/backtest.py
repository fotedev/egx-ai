"""Monthly-rebalance walk-forward backtest with commissions, in EGP and USD.

The strategy rebalances on the first trading day of each month inside the test
window: the model (trained strictly on earlier data) produces expected 5-day
returns, the OR layer converts them into weights, and the portfolio drifts
until the next rebalance. Commissions are charged on turnover; the remainder
sits in cash (zero yield). Benchmarks: equal-weight basket (EGX30 proxy), the
EGX30 index when Yahoo serves it, T-bills at a constant yield, and a plain
USD holding.
"""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")  # headless-safe: charts are written to files, never shown

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from egx_ai.config import REPORTS_DIR, ensure_dirs, load_settings  # noqa: E402
from egx_ai.data.prices import load_close_matrix, load_series  # noqa: E402
from egx_ai.features import load_dataset  # noqa: E402
from egx_ai.model import expected_returns_at  # noqa: E402
from egx_ai.portfolio import build_weights  # noqa: E402

LOGGER = logging.getLogger(__name__)

TRADING_DAYS = 252


def turnover_cost(old: dict[str, float], new: dict[str, float], commission: float) -> float:
    traded = set(old) | set(new)
    return sum(abs(new.get(t, 0.0) - old.get(t, 0.0)) for t in traded) * commission


def compute_metrics(curve: pd.Series, tbill_rate: float) -> dict[str, float]:
    daily = curve.pct_change().dropna()
    total = curve.iloc[-1] / curve.iloc[0] - 1.0
    years = max((curve.index[-1] - curve.index[0]).days / 365.25, 1e-6)
    cagr = (1.0 + total) ** (1.0 / years) - 1.0
    std = daily.std()
    vol = float(std * np.sqrt(TRADING_DAYS))
    rf_daily = (1.0 + tbill_rate) ** (1.0 / TRADING_DAYS) - 1.0
    sharpe = float((daily.mean() - rf_daily) / std * np.sqrt(TRADING_DAYS)) if std > 0 else 0.0
    return {
        "total_return": float(total),
        "cagr": float(cagr),
        "volatility": vol,
        "sharpe": sharpe,
        "max_drawdown": float((curve / curve.cummax() - 1.0).min()),
    }


def _rebalance_dates(dates: pd.DatetimeIndex) -> set[pd.Timestamp]:
    series = pd.Series(dates, index=dates)
    return set(series.groupby([series.index.year, series.index.month]).first())


def run_backtest(settings: dict | None = None) -> dict:
    settings = settings or load_settings()
    ensure_dirs()
    cfg = settings["backtest"]
    commission = cfg["commission_per_side"]
    tbill_rate = cfg["tbill_annual_rate"]

    matrix = load_close_matrix(settings).dropna(how="any")
    rets = matrix.pct_change()

    dataset = load_dataset(settings)
    test_start = matrix.index[-1] - pd.DateOffset(months=cfg["months"])
    dates = matrix.index[matrix.index >= test_start]
    if len(dates) < 60:
        raise ValueError("Test window too short; increase history_years or reduce backtest months.")
    LOGGER.info("backtest window: %s -> %s (%d trading days)", dates[0].date(), dates[-1].date(), len(dates))

    usd = load_series(settings["macro"]["usd_ticker"]).reindex(dates).ffill()
    usd_norm = usd / usd.iloc[0]

    rebalance_set = _rebalance_dates(dates)
    equity = pd.Series(index=dates, dtype=float, name="strategy_egp")
    weights: dict[str, float] = {}
    rebalance_weights: dict[pd.Timestamp, dict[str, float]] = {}
    value = 1.0
    for date in dates:
        if date in rebalance_set:
            expected = expected_returns_at(date, dataset, settings)
            new_weights = build_weights(expected, date, settings)
            value *= 1.0 - turnover_cost(weights, new_weights, commission)
            weights = dict(new_weights)
            rebalance_weights[date] = dict(new_weights)
        day_ret = rets.loc[date].fillna(0.0)
        gross = sum(w * day_ret.get(t, 0.0) for t, w in weights.items())
        value *= 1.0 + gross
        if 1.0 + gross != 0.0:
            weights = {t: w * (1.0 + day_ret.get(t, 0.0)) / (1.0 + gross) for t, w in weights.items()}
        equity.loc[date] = value

    curves: dict[str, pd.Series] = {
        "strategy_egp": equity,
        "basket_egx30_proxy": matrix.loc[dates].div(matrix.loc[dates[0]]).mean(axis=1),
        "tbills_egp": pd.Series(
            ((1.0 + tbill_rate) ** (1.0 / TRADING_DAYS)) ** np.arange(len(dates)), index=dates
        ),
        "usd_egp": usd_norm,
    }
    try:
        bench = load_series(settings["macro"]["benchmark_ticker"]).reindex(dates).ffill()
        if bench.notna().sum() > 60:
            curves["egx30_index"] = bench / bench.dropna().iloc[0]
        else:
            LOGGER.info("Benchmark series too sparse; using the EGX30 basket proxy only.")
    except FileNotFoundError:
        LOGGER.info("No cached benchmark index; using the equal-weight basket as EGX30 proxy.")

    metrics = {name: compute_metrics(curve, tbill_rate) for name, curve in curves.items()}
    metrics["strategy_in_usd"] = compute_metrics(equity / usd_norm, tbill_rate)
    metrics_df = pd.DataFrame(metrics).T
    metrics_df.to_csv(REPORTS_DIR / "backtest_metrics.csv")

    _plot_equity(curves, equity / usd_norm)
    _plot_weights(rebalance_weights)
    return {
        "metrics": metrics_df,
        "charts": [
            str(REPORTS_DIR / "equity_curves.png"),
            str(REPORTS_DIR / "weights_over_time.png"),
        ],
    }


def _plot_equity(curves: dict[str, pd.Series], strategy_usd: pd.Series) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, curve in curves.items():
        ax.plot(curve.index, curve.values, label=name)
    ax.plot(strategy_usd.index, strategy_usd.values, "--", label="strategy_in_usd")
    ax.set_title("EGX-AI backtest — all curves start at 1.0")
    ax.set_ylabel("growth of 1 (EGP terms; USD where labeled)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "equity_curves.png", dpi=150)
    plt.close(fig)


def _plot_weights(rebalance_weights: dict[pd.Timestamp, dict[str, float]]) -> None:
    if not rebalance_weights:
        return
    frame = pd.DataFrame.from_dict(rebalance_weights, orient="index").fillna(0.0).sort_index()
    ax = frame.plot.area(figsize=(10, 6), alpha=0.85, linewidth=0)
    ax.set_title("Portfolio weights at each monthly rebalance")
    ax.set_ylabel("weight")
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "weights_over_time.png", dpi=150)
    plt.close(fig)
