"""Monthly-rebalance walk-forward backtest with commissions, in EGP and USD.

The strategy rebalances on the first trading day of each month inside the test
window: the model (trained strictly on earlier data) produces expected 5-day
returns, the OR layer converts them into weights, and the portfolio drifts
until the next rebalance. Commissions are charged on turnover; the remainder
sits in cash (zero yield). Benchmarks: equal-weight basket (EGX30 proxy), the
EGX30 index when Yahoo serves it, T-bills at a constant yield, and a plain
USD holding.

run_backtest_core() separates signal generation from portfolio mechanics so
placebo runs can re-use the identical machinery with permuted views.
"""

from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")  # headless-safe: charts are written to files, never shown

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from egx_ai.config import REPORTS_DIR, ensure_dirs, load_settings  # noqa: E402
from egx_ai.data.prices import load_close_matrix, load_series  # noqa: E402
from egx_ai.data.rates import load_tbill_daily  # noqa: E402
from egx_ai.features import load_dataset  # noqa: E402
from egx_ai.model import expected_returns_at  # noqa: E402
from egx_ai.portfolio import build_weights  # noqa: E402

LOGGER = logging.getLogger(__name__)

TRADING_DAYS = 252


def turnover_cost(old: dict[str, float], new: dict[str, float], commission: float) -> float:
    traded = set(old) | set(new)
    return sum(abs(new.get(t, 0.0) - old.get(t, 0.0)) for t in traded) * commission


def compute_metrics(curve: pd.Series, tbill_rate: float, rf_curve: pd.Series | None = None) -> dict[str, float]:
    daily = curve.pct_change().dropna()
    total = curve.iloc[-1] / curve.iloc[0] - 1.0
    years = max((curve.index[-1] - curve.index[0]).days / 365.25, 1e-6)
    cagr = (1.0 + total) ** (1.0 / years) - 1.0
    std = daily.std()
    vol = float(std * np.sqrt(TRADING_DAYS))
    if rf_curve is not None:
        rf_daily = (1.0 + rf_curve.reindex(daily.index)) ** (1.0 / TRADING_DAYS) - 1.0
    else:
        rf_daily = pd.Series((1.0 + tbill_rate) ** (1.0 / TRADING_DAYS) - 1.0, index=daily.index)
    sharpe = float((daily - rf_daily).mean() / std * np.sqrt(TRADING_DAYS)) if std > 0 else 0.0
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


def _simulate(
    views: dict[pd.Timestamp, pd.Series],
    dates: pd.DatetimeIndex,
    rets: pd.DataFrame,
    settings: dict,
) -> tuple[pd.Series, list[dict]]:
    """Fixed-weight drift loop given {rebalance_date -> expected-return Series}."""
    commission = settings["backtest"]["commission_per_side"]
    weights: dict[str, float] = {}
    value = 1.0
    equity = pd.Series(index=dates, dtype=float, name="strategy_egp")
    rebalances: list[dict] = []
    for date in dates:
        if date in views:
            new_weights = build_weights(views[date], date, settings)
            value *= 1.0 - turnover_cost(weights, new_weights, commission)
            weights = dict(new_weights)
            rebalances.append({"date": date, "weights": dict(new_weights)})
        day_ret = rets.loc[date].fillna(0.0)
        gross = sum(w * day_ret.get(t, 0.0) for t, w in weights.items())
        value *= 1.0 + gross
        if 1.0 + gross != 0.0:
            weights = {t: w * (1.0 + day_ret.get(t, 0.0)) / (1.0 + gross) for t, w in weights.items()}
        equity.loc[date] = value
    return equity, rebalances


def run_backtest_core(settings: dict, months: int | None = None, end_offset: int = 0) -> dict:
    """Signal generation + portfolio simulation over one test window.

    months defaults to settings['backtest']['months']; end_offset shifts the
    window end backwards so sweeps can test overlapping-but-different windows.
    """
    months = months or settings["backtest"]["months"]

    matrix = load_close_matrix(settings).dropna(how="any")
    rets = matrix.pct_change()
    dataset = load_dataset(settings)

    end = matrix.index[-1] - pd.DateOffset(months=end_offset)
    start = end - pd.DateOffset(months=months)
    dates = matrix.index[(matrix.index >= start) & (matrix.index <= end)]
    if len(dates) < 60:
        raise ValueError("Test window too short; increase history_years or reduce backtest months.")
    LOGGER.info(
        "backtest window: %s -> %s (%d trading days)", dates[0].date(), dates[-1].date(), len(dates)
    )

    rebalance_set = _rebalance_dates(dates)
    views: dict[pd.Timestamp, pd.Series] = {}
    for date in dates:
        if date in rebalance_set:
            views[date] = expected_returns_at(date, dataset, settings)

    equity, rebalances = _simulate(views, dates, rets, settings)
    rf_curve = load_tbill_daily(settings, dates)
    if rf_curve is None:
        LOGGER.warning("Historical T-bill series unavailable; Sharpe/benchmark use the constant fallback rate.")
    return {
        "matrix": matrix,
        "rets": rets,
        "dates": dates,
        "rebalance_set": rebalance_set,
        "equity": equity,
        "rebalances": rebalances,
        "views": views,
        "rf_curve": rf_curve,
    }


def placebo_backtest(
    views: dict[pd.Timestamp, pd.Series],
    dates: pd.DatetimeIndex,
    rets: pd.DataFrame,
    settings: dict,
    rf_curve: pd.Series | None = None,
    n_runs: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    """Re-solve the portfolio loop with view values permuted across tickers at
    each rebalance: preserves the signals' distribution, destroys their pairing
    with specific stocks. If real performance sits inside this distribution,
    the return comes from the optimizer's prior, not the model."""
    rng = np.random.default_rng(seed)
    rows = []
    for run in range(n_runs):
        permuted = {
            date: pd.Series(rng.permutation(v.values), index=v.index) for date, v in views.items()
        }
        equity, _ = _simulate(permuted, dates, rets, settings)
        metrics = compute_metrics(equity, settings["backtest"]["tbill_annual_rate"], rf_curve=rf_curve)
        rows.append({"run": run, "total_return": metrics["total_return"], "sharpe": metrics["sharpe"]})
    return pd.DataFrame(rows)


def basket_curve(core: dict) -> pd.Series:
    """Equal-weight buy-and-hold basket proxy for a core window."""
    matrix, dates = core["matrix"], core["dates"]
    return matrix.loc[dates].div(matrix.loc[dates[0]]).mean(axis=1)


def write_attribution(core: dict) -> None:
    """Per-rebalance weights and next-month portfolio return."""
    rows = []
    rebalances = core["rebalances"]
    for i, record in enumerate(rebalances):
        next_date = rebalances[i + 1]["date"] if i + 1 < len(rebalances) else core["dates"][-1]
        month_return = core["equity"].loc[next_date] / core["equity"].loc[record["date"]] - 1.0
        rows.append(
            {
                "rebalance_date": record["date"].date(),
                "month_return": float(month_return),
                "weights": json.dumps({k: round(v, 4) for k, v in record["weights"].items()}),
            }
        )
    pd.DataFrame(rows).to_csv(REPORTS_DIR / "rebalance_attribution.csv", index=False)


def run_backtest(settings: dict | None = None) -> dict:
    settings = settings or load_settings()
    ensure_dirs()
    core = run_backtest_core(settings)
    equity, dates = core["equity"], core["dates"]
    rf_curve = core["rf_curve"]
    tbill_rate = settings["backtest"]["tbill_annual_rate"]

    usd = load_series(settings["macro"]["usd_ticker"]).reindex(dates).ffill()
    usd_norm = usd / usd.iloc[0]

    curves: dict[str, pd.Series] = {
        "strategy_egp": equity,
        "basket_egx30_proxy": basket_curve(core),
    }
    if rf_curve is not None:
        curves["tbills_egp_hist"] = ((1.0 + rf_curve) ** (1.0 / TRADING_DAYS)).cumprod()
    else:
        curves["tbills_egp"] = pd.Series(
            ((1.0 + tbill_rate) ** (1.0 / TRADING_DAYS)) ** np.arange(len(dates)), index=dates
        )
    curves["usd_egp"] = usd_norm
    try:
        bench = load_series(settings["macro"]["benchmark_ticker"]).reindex(dates).ffill()
        if bench.notna().sum() > 60:
            curves["egx30_index"] = bench / bench.dropna().iloc[0]
        else:
            LOGGER.info("Benchmark series too sparse; using the EGX30 basket proxy only.")
    except FileNotFoundError:
        LOGGER.info("No cached benchmark index; using the equal-weight basket as EGX30 proxy.")

    metrics = {
        name: compute_metrics(curve, tbill_rate, rf_curve=rf_curve) for name, curve in curves.items()
    }
    metrics["strategy_in_usd"] = compute_metrics(equity / usd_norm, tbill_rate, rf_curve=rf_curve)
    metrics_df = pd.DataFrame(metrics).T
    metrics_df.to_csv(REPORTS_DIR / "backtest_metrics.csv")

    write_attribution(core)
    _plot_equity(curves, equity / usd_norm)
    _plot_weights({r["date"]: r["weights"] for r in core["rebalances"]})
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
