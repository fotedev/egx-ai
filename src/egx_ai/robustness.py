"""Robustness suite: placebo permutation test, multi-window sweep, attribution.

The placebo test answers the only question that matters about a strong backtest
with a weak signal: does the return come from the model's ranking or from the
optimizer's prior? Placebo runs permute each rebalance's expected-return values
across tickers and re-solve the identical portfolio machinery.
"""

from __future__ import annotations

import logging

import pandas as pd

from egx_ai.backtest import (
    basket_curve,
    compute_metrics,
    placebo_backtest,
    run_backtest_core,
    write_attribution,
)
from egx_ai.config import REPORTS_DIR, ensure_dirs, load_settings

LOGGER = logging.getLogger(__name__)

SWEEP_MONTHS = (12, 18, 24)
SWEEP_END_OFFSETS = (0, 6)


def run_robustness(settings: dict | None = None, n_placebo: int = 20, seed: int = 42) -> dict:
    settings = settings or load_settings()
    ensure_dirs()
    tbill_rate = settings["backtest"]["tbill_annual_rate"]

    LOGGER.info("primary window: real backtest...")
    core = run_backtest_core(settings)
    write_attribution(core)
    real = compute_metrics(core["equity"], tbill_rate, rf_curve=core["rf_curve"])
    basket = compute_metrics(basket_curve(core), tbill_rate, rf_curve=core["rf_curve"])

    LOGGER.info("placebo: %d permuted-view runs...", n_placebo)
    placebo_df = placebo_backtest(
        core["views"],
        core["dates"],
        core["rets"],
        settings,
        rf_curve=core["rf_curve"],
        n_runs=n_placebo,
        seed=seed,
    )

    LOGGER.info("multi-window sweep: months %s x end offsets %s...", SWEEP_MONTHS, SWEEP_END_OFFSETS)
    sweep_rows = []
    for months in SWEEP_MONTHS:
        for offset in SWEEP_END_OFFSETS:
            window = run_backtest_core(settings, months=months, end_offset=offset)
            strat = compute_metrics(window["equity"], tbill_rate, rf_curve=window["rf_curve"])
            bench = compute_metrics(basket_curve(window), tbill_rate, rf_curve=window["rf_curve"])
            sweep_rows.append(
                {
                    "window_months": months,
                    "end_offset_months": offset,
                    "strategy_total_return": strat["total_return"],
                    "strategy_sharpe": strat["sharpe"],
                    "basket_total_return": bench["total_return"],
                    "beats_basket": strat["total_return"] > bench["total_return"],
                }
            )
    sweep_df = pd.DataFrame(sweep_rows)

    summary_df = pd.concat(
        [
            pd.DataFrame(
                [{"mode": "real", "run": -1, "total_return": real["total_return"], "sharpe": real["sharpe"]}]
            ),
            placebo_df,
        ],
        ignore_index=True,
    )
    summary_df.to_csv(REPORTS_DIR / "robustness.csv", index=False)
    sweep_df.to_csv(REPORTS_DIR / "robustness_windows.csv", index=False)

    _print_verdict(real, basket, placebo_df, sweep_df)
    return {"real": real, "basket": basket, "placebo": placebo_df, "sweep": sweep_df}


def _print_verdict(
    real: dict, basket: dict, placebo_df: pd.DataFrame, sweep_df: pd.DataFrame
) -> None:
    p = placebo_df["total_return"]
    print("\n=== Robustness verdict ===")
    print(f"real strategy   : {real['total_return']: .1%} total, Sharpe {real['sharpe']:.2f}")
    print(f"basket proxy    : {basket['total_return']: .1%} total, Sharpe {basket['sharpe']:.2f}")
    print(
        f"placebo (n={len(placebo_df)})   : median {p.median(): .1%}, "
        f"q25 {p.quantile(0.25): .1%}, q75 {p.quantile(0.75): .1%}, "
        f"min {p.min(): .1%}, max {p.max(): .1%}"
    )
    if real["total_return"] > p.max():
        print("verdict: real beats EVERY placebo — the model's ranking adds value beyond the optimizer.")
    elif real["total_return"] > p.quantile(0.75):
        print("verdict: real is in the top placebo quartile — suggestive, not conclusive.")
    else:
        print(
            "verdict: real sits INSIDE the placebo distribution — the backtest return is the "
            "optimizer's, not the model's. Do not treat it as an edge."
        )
    beats = int(sweep_df["beats_basket"].sum())
    print(f"window sweep: strategy beat the basket in {beats}/{len(sweep_df)} windows.")
    print(
        "details: reports/robustness.csv, reports/robustness_windows.csv, "
        "reports/rebalance_attribution.csv"
    )
