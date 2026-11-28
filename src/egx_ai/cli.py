"""EGX-AI command-line interface (run via: uv run egx-ai <command>)."""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from egx_ai.config import load_settings
from egx_ai.features import load_dataset

LOGGER = logging.getLogger(__name__)


def _print_train(metrics: dict) -> None:
    print("Walk-forward validation (expanding window, horizon-embargoed):")
    print(f"  model MAE      : {metrics['mae']:.4f}")
    print(f"  naive MAE      : {metrics['mae_naive']:.4f}   <- 'tomorrow = today' baseline")
    print(f"  direction acc  : {metrics['direction_acc']:.3f}")
    print(f"  rank IC        : {metrics['ic']:.3f}   (Spearman, pooled)")
    print(f"  scored rows    : {metrics['rows']}")
    if metrics["mae"] >= metrics["mae_naive"]:
        print("  WARNING: the model does not beat the naive baseline yet — treat its signals with suspicion.")


def _print_backtest(result: dict) -> None:
    frame = result["metrics"].copy()
    for col in ("total_return", "cagr", "volatility", "max_drawdown"):
        frame[col] = frame[col].map(lambda v: f"{v: .1%}")
    frame["sharpe"] = frame["sharpe"].map(lambda v: f"{v: .2f}")
    print(frame.to_string())
    print("\nCharts and metrics written to reports/.")


def cmd_pull_data(args) -> None:
    from egx_ai.data.prices import pull_prices
    from egx_ai.data.rates import fetch_tbill_monthly

    frames = pull_prices(args.years)
    rates = fetch_tbill_monthly(load_settings())
    rates_note = "T-bill series cached" if rates is not None else "T-bill fetch failed (constant-rate fallback)"
    print(f"Cached {len(frames)} price series under data/prices/; {rates_note}.")


def cmd_features(args) -> None:
    dataset = load_dataset(load_settings())
    labeled = int(dataset["fwd_ret_5d"].notna().sum())
    print(
        f"Dataset: {len(dataset)} rows ({labeled} labeled), "
        f"{dataset['date'].min().date()} -> {dataset['date'].max().date()}, "
        f"{dataset['ticker'].nunique()} tickers."
    )


def cmd_train(args) -> None:
    from egx_ai.model import walk_forward_scores

    settings = load_settings()
    _print_train(walk_forward_scores(load_dataset(settings), settings))


def cmd_optimize(args) -> None:
    from egx_ai.model import expected_returns_at
    from egx_ai.portfolio import build_weights, filter_universe

    settings = load_settings()
    dataset = load_dataset(settings)
    asof = pd.Timestamp(args.asof) if args.asof else dataset["date"].max()
    expected = expected_returns_at(asof, dataset, settings)
    expected = filter_universe(expected, settings, shariah=args.shariah)
    weights = build_weights(expected, asof, settings)
    print(f"Portfolio weights as of {asof.date()}" + (" (Shariah mode):" if args.shariah else ":"))
    for ticker, weight in sorted(weights.items(), key=lambda kv: -kv[1]):
        print(f"  {ticker:<10} {weight:6.1%}")


def cmd_backtest(args) -> None:
    from egx_ai.backtest import run_backtest

    _print_backtest(run_backtest(load_settings()))


def cmd_collect_news(args) -> None:
    from egx_ai.data.news import collect_news

    stats = collect_news()
    print(f"New items: {stats['new_items']}; per-feed candidates: {stats['feeds']}")


def cmd_collect_disclosures(args) -> None:
    from egx_ai.data.disclosures import collect_disclosures

    stats = collect_disclosures(load_settings())
    print(f"EGX disclosures: {stats['found']} on the listing, {stats['new_items']} new.")


def cmd_robustness(args) -> None:
    from egx_ai.robustness import run_robustness

    run_robustness(load_settings(), n_placebo=args.runs)


def cmd_paper_trade(args) -> None:
    from egx_ai.paper import paper_trade

    result = paper_trade(load_settings())
    if result["appended"]:
        print(f"Decision recorded for {result['date']}.")
    else:
        print(f"Decision for {result['date']} already recorded; nothing appended.")


def cmd_track_report(args) -> None:
    from egx_ai.paper import track_report

    report = track_report(load_settings())
    if report.empty:
        print("No decisions recorded yet; run: uv run egx-ai paper-trade")
        return
    print(report.to_string(index=False))


def cmd_run_all(args) -> None:
    from egx_ai.backtest import run_backtest
    from egx_ai.data.prices import pull_prices
    from egx_ai.data.rates import fetch_tbill_monthly
    from egx_ai.model import walk_forward_scores

    pull_prices(args.years)
    settings = load_settings()
    fetch_tbill_monthly(settings)  # best effort; backtest falls back to the constant rate
    _print_train(walk_forward_scores(load_dataset(settings), settings))
    _print_backtest(run_backtest(settings))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="egx-ai", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    pull = sub.add_parser("pull-data", help="download and cache price history")
    pull.add_argument("--years", type=int, default=None)
    pull.set_defaults(func=cmd_pull_data)

    sub.add_parser("features", help="build the pooled feature dataset").set_defaults(func=cmd_features)
    sub.add_parser("train", help="walk-forward validation vs the naive baseline").set_defaults(func=cmd_train)

    optimize = sub.add_parser("optimize", help="portfolio weights as of a date")
    optimize.add_argument("--asof", type=str, default=None)
    optimize.add_argument("--shariah", action="store_true", help="restrict to the Shariah-compliant universe")
    optimize.set_defaults(func=cmd_optimize)

    sub.add_parser("backtest", help="monthly-rebalance walk-forward backtest").set_defaults(func=cmd_backtest)
    sub.add_parser("collect-news", help="collect news headlines into data/news/").set_defaults(func=cmd_collect_news)
    sub.add_parser("collect-disclosures", help="collect official EGX disclosure metadata").set_defaults(
        func=cmd_collect_disclosures
    )

    robustness = sub.add_parser("robustness", help="placebo test + multi-window sweep")
    robustness.add_argument("--runs", type=int, default=20, help="number of placebo runs")
    robustness.set_defaults(func=cmd_robustness)

    sub.add_parser("paper-trade", help="record today's decision into data/decisions/").set_defaults(
        func=cmd_paper_trade
    )
    sub.add_parser("track-report", help="realized outcome of matured paper decisions").set_defaults(
        func=cmd_track_report
    )

    run_all = sub.add_parser("run-all", help="pull-data -> train -> backtest")
    run_all.add_argument("--years", type=int, default=None)
    run_all.set_defaults(func=cmd_run_all)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
