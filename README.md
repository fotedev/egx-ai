# EGX-AI

[https://github.com/fotedev/egx-ai](https://github.com/fotedev/egx-ai)

An open-source **decision-support prototype** for the Egyptian Exchange (EGX):
machine-learning signals, operations-research portfolio construction, and a
strict walk-forward backtest that reports results in EGP **and** USD.

> **Educational / decision-support tool — not investment advice.** Direct
> investment advisory services in Egypt require an FRA license; this project
> deliberately stays on the analysis side of that line.

## Why this exists

Egyptian retail investors are routinely fooled by EGP-denominated returns: a
stock "up 40%" can be losing money in USD or after inflation, and the real
hurdle is beating T-bills, not just "making money". This project builds the
honest version of the pipeline:

1. **Quant layer** — LightGBM on tabular features (RSI, MACD, realized vol,
   multi-horizon momentum, volatility regime, USD/EGP and gold momentum,
   basket-relative returns, leave-one-out sector excess) predicts the forward
   5-day return per stock. Validated walk-forward with an expanding training
   window and a horizon-embargoed gap; **always compared against the naive
   baseline** ("tomorrow = today") before anyone trusts it.
2. **OR layer** — expected returns enter **Black-Litterman** as absolute views
   on top of an equal-weight market prior; covariance uses **Ledoit-Wolf**
   shrinkage; a hard 25% per-stock cap prevents the classic Markowitz blow-up.
   Fallback chain: BL/max-Sharpe → HRP → capped equal weights.
3. **News layer** — an RSS collector stores Arabic EGX headlines with precise
   UTC timestamps in `data/news/news.jsonl` (committed). Run hourly on GitHub
   Actions so the dataset accumulates from day one — today's headlines are
   training data in two years.

## Honest-evaluation rules baked into the code

- Walk-forward only: training data always ends **before** the tested period.
  No random `train_test_split` anywhere.
- The `train` command prints the model next to the naive baseline and warns
  when the model loses.
- The backtest charges commissions per side on turnover.
- Benchmarks: EGX30 proxy basket (or the index when Yahoo serves it),
  T-bills at a configurable yield, and a plain USD holding.
- Feature rows are guarded by a leakage test (changing strictly-future prices
  must not change past features — see `tests/test_features.py`).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned (quant
library wheels are not yet reliable on the newest 3.14).

```bash
git clone https://github.com/fotedev/egx-ai && cd egx-ai
uv sync                      # creates .venv on Python 3.12 and installs deps
uv run egx-ai pull-data      # 5y of EGX equities + USD/EGP + gold → data/prices/
uv run egx-ai train          # walk-forward metrics vs the naive baseline
uv run egx-ai backtest       # monthly-rebalance backtest → reports/
uv run egx-ai collect-news   # headlines → data/news/news.jsonl
uv run egx-ai run-all        # everything above in one shot
uv run pytest                # smoke tests
```

Reports land in `reports/`: `equity_curves.png`, `weights_over_time.png`,
`backtest_metrics.csv`.

## CLI

| command | what it does |
| --- | --- |
| `pull-data [--years N]` | download + cache Yahoo Finance history |
| `features` | build the pooled (date, ticker) feature table |
| `train` | walk-forward validation vs the naive baseline |
| `optimize [--asof DATE] [--shariah]` | Black-Litterman weights for a date / universe |
| `backtest` | monthly-rebalance walk-forward backtest |
| `collect-news` | collect RSS headlines (dedup by URL) |
| `robustness [--runs N]` | placebo test + multi-window sweep + attribution |
| `paper-trade` | record today's decision into the public track record |
| `track-report` | realized 5-day outcome of matured paper decisions |
| `run-all` | pull-data → train → backtest |

## Configuration

Everything tunable lives in `config/settings.yaml`: the ticker universe
(EGX30 leaders with `.CA` suffixes), the FX/gold tickers, model
hyperparameters, the 25% weight cap, commission per side (default 0.35%), the
T-bill yield used as the risk-free benchmark (update it from CBE corridor
rates), and the news feeds/keywords.

yfinance coverage of EGX varies per ticker — `pull-data` logs any series that
came back empty; remove or replace those in the config.

## Data sources (verified 2026-11-28)

Every source below was probed live before integration; dead ends are listed so
nobody re-probes them.

| need | source | method | status |
| --- | --- | --- | --- |
| Egypt 3M T-bill yield | investing.com `rates-bonds/egypt-3-month-bond-yield` | public HTML table, accumulated daily into `data/prices/` | working |
| EGX30 index | investing.com `indices/egx30` | same accumulator | working |
| EGX disclosures | egx.com.eg `NewsSearch.aspx` | rendered via r.jina.ai; listing metadata (title/company/date/NewsID), ~10 latest per run | working (detail pages need a headless browser — roadmap) |
| Arabic news | Arab Finance RSS, Amwal Al Ghad WP-REST JSON, Enterprise Arabic | feedparser / wp-json | working |
| English news | Enterprise Egypt, Egypt Independent business | RSS | working |
| USD/EGP + gold + equities | Yahoo Finance (yfinance, `.CA` suffixes) | `pull-data` | working |

**Verified dead ends:** FRED and EconDB have no Egypt T-bill series;
TradingEconomics/WorldGovernmentBonds hide series behind JS; egx.com.eg serves
empty JS shells even to TLS-impersonated browsers (hence the renderer); Zawya,
Reuters, Asharq Business, Al Borsa, Hapi — blocked or dead. The official EGX33
constituents page does not render through any verified path, so the Shariah
list stays a manual seed config until a headless-browser round.

The T-bill and EGX30 caches **accumulate** — each `pull-data` adds the latest
daily window. Until they cover ≥90% of a backtest window, the risk-free rate
falls back to the constant in `settings.yaml` with an explicit warning.

## Data collection

`data/news/news.jsonl` is committed so the Arabic dataset grows in the repo.
`.github/workflows/collect-news.yml` runs hourly once pushed to GitHub
(`workflow_dispatch` lets you trigger it manually). Feed failures are logged
and skipped; feeds are configured in `settings.yaml`.

## Robustness

A strong backtest with a weak signal is a red flag, so `robustness`
stress-tests the result before anyone believes it:

- **Placebo test** — re-solves the identical portfolio machinery with each
  rebalance's expected returns randomly permuted across stocks. If the real
  return sits inside the placebo distribution, the return belongs to the
  optimizer's prior, not the model.
- **Multi-window sweep** — the backtest repeated over 12/18/24-month windows
  ending at different offsets: does it beat the basket consistently or once?
- **Per-rebalance attribution** — which monthly decisions drove the result.

```bash
uv run egx-ai robustness     # -> reports/robustness.csv, robustness_windows.csv
```

## Paper trading

`paper-trade` records each trading day's expected returns and portfolio
weights into `data/decisions/decisions.jsonl` (committed) — a public,
timestamped track record that accumulates without hindsight. The GitHub
Action runs it Sunday–Thursday after the EGX close. Weights are research
artifacts, not investment advice.

```bash
uv run egx-ai paper-trade
```

## Dashboard

```bash
uv run streamlit run src/egx_ai/dashboard.py
```

Five tabs: **Overview** (backtest metrics + charts), **Portfolio** (live
Black-Litterman weights with a Shariah toggle), **Stocks** (per-ticker SHAP
drivers and an Arabic decision rationale), **News** (the collected Arabic
dataset), and **Track record** (the committed paper-trading decisions).

Explanations use LightGBM's native SHAP (`pred_contrib`) — no extra
dependency — and the Arabic rationales are deterministic templates built from
the top contributing features. LLM-polished prose remains a roadmap item.

## Shariah mode

`shariah.compliant` in `settings.yaml` holds the compliant universe (the
default seed list excludes the conventional bank, financial services, and the
diversified holding). Apply it with:

```bash
uv run egx-ai optimize --shariah
```

or the dashboard toggle. **Verify the list against the official semiannual
EGX33 constituents before relying on it** — it is a research seed, not a
certified index replication.

## Roadmap

- [x] Live paper trading with a public track record (`track-report` shows matured outcomes)
- [x] SHAP feature attributions + Arabic decision rationale
- [x] EGX33 Shariah-compliant filter (seed list — verify vs official constituents)
- [x] Streamlit dashboard
- [ ] LLM-polished Arabic explanations (API layer; deterministic rationales shipped)
- [ ] Historical T-bill series from a real source — the rates layer
  (`data/rates.py`) is built and degrades gracefully to the constant fallback,
  but no reliable keyless provider exists for Egyptian T-bill history (FRED and
  EconDB have no series; CBE publishes auctions as PDFs). Plug a source into
  `fetch_tbill_monthly` to activate it.

## Disclaimer

This repository is a research and education prototype. Nothing here is a
recommendation to buy or sell any security. Performance figures come from
backtests with simplifying assumptions (constant T-bill yield, zero-yield
cash, monthly rebalancing) and do not represent achievable results.
