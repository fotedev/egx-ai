"""EGX-AI dashboard (Streamlit, artifact-driven — no slow recompute on load).

Run:  uv run streamlit run src/egx_ai/dashboard.py
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from egx_ai.config import DECISIONS_PATH, NEWS_PATH, REPORTS_DIR, load_settings
from egx_ai.explain import arabic_rationale, explain_tickers, feature_display_name
from egx_ai.features import load_dataset
from egx_ai.model import expected_returns_at
from egx_ai.paper import track_report
from egx_ai.portfolio import build_weights, filter_universe

st.set_page_config(page_title="EGX-AI", page_icon="📊", layout="wide")


@st.cache_data(show_spinner="Training the model and optimizing the portfolio...")
def compute_live(shariah: bool):
    """One cached compute powering the Portfolio and Stocks tabs."""
    settings = load_settings()
    dataset = load_dataset(settings)
    asof = dataset["date"].max()
    expected = expected_returns_at(asof, dataset, settings)
    filtered = filter_universe(expected, settings, shariah=shariah)
    weights = build_weights(filtered, asof, settings)
    explanations = explain_tickers(asof, dataset, settings)
    return str(asof.date()), expected, weights, explanations


@st.cache_data(ttl=600, show_spinner=False)
def load_news(limit: int = 50) -> pd.DataFrame:
    if not NEWS_PATH.exists():
        return pd.DataFrame(columns=["published_at_utc", "source", "title", "url"])
    rows = []
    with NEWS_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    df = pd.DataFrame(rows)
    cols = [c for c in ("published_at_utc", "source", "title", "url") if c in df.columns]
    return df[cols].tail(limit).iloc[::-1].reset_index(drop=True)


@st.cache_data(ttl=600, show_spinner=False)
def load_decisions() -> pd.DataFrame:
    if not DECISIONS_PATH.exists():
        return pd.DataFrame(columns=["date", "weights"])
    rows = []
    with DECISIONS_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            weights = ", ".join(
                f"{k}: {v:.0%}"
                for k, v in sorted(rec.get("weights", {}).items(), key=lambda kv: -kv[1])
                if v > 0
            )
            rows.append({"date": rec.get("date"), "weights": weights})
    return pd.DataFrame(rows)


def _metrics_table() -> None:
    path = REPORTS_DIR / "backtest_metrics.csv"
    if not path.exists():
        st.info("Run `uv run egx-ai backtest` first — no backtest metrics found.")
        return
    metrics = pd.read_csv(path, index_col=0)
    for col in ("total_return", "cagr", "volatility", "max_drawdown"):
        if col in metrics.columns:
            metrics[col] = metrics[col].map(lambda v: f"{v: .1%}")
    if "sharpe" in metrics.columns:
        metrics["sharpe"] = metrics["sharpe"].map(lambda v: f"{v: .2f}")
    st.dataframe(metrics, use_container_width=True)


def _charts() -> None:
    for name, caption in (
        ("equity_curves.png", "Backtest equity curves (all start at 1.0)"),
        ("weights_over_time.png", "Portfolio weights at each monthly rebalance"),
    ):
        path = REPORTS_DIR / name
        if path.exists():
            st.image(str(path), caption=caption)


def main() -> None:
    st.title("EGX-AI — Egyptian Exchange decision-support prototype")
    st.caption("Educational / decision-support tool. Weights are research artifacts, not investment advice.")

    overview, portfolio, stocks, news, record = st.tabs(
        ["Overview", "Portfolio", "Stocks", "News", "Track record"]
    )

    with overview:
        st.subheader("Backtest metrics (18-month walk-forward)")
        _metrics_table()
        _charts()

    with portfolio:
        shariah = st.toggle("Shariah-compliant universe only", value=False)
        asof_str, expected, weights, _ = compute_live(shariah)
        st.markdown(f"Decisions as of **{asof_str}** (latest available close).")
        weights_df = pd.DataFrame(
            sorted(weights.items(), key=lambda kv: -kv[1]), columns=["ticker", "weight"]
        )
        st.dataframe(
            weights_df.style.format({"weight": "{:.1%}"}), use_container_width=True, height=380
        )
        exp_df = (
            expected.sort_values(ascending=False)
            .rename("expected_5d_return")
            .reset_index()
            .rename(columns={"index": "ticker"})
        )
        st.dataframe(exp_df, use_container_width=True, height=380)

    with stocks:
        _, _, _, explanations = compute_live(False)
        ticker = st.selectbox("Ticker", explanations["ticker"])
        row = explanations.set_index("ticker").loc[ticker]
        st.metric("Expected 5-day return", f"{row['expected_return_5d']:+.2%}")
        left, right = st.columns(2)
        with left:
            st.markdown("**Top positive drivers (SHAP)**")
            for feature, value in row["top_positive"]:
                st.write(f"- {feature_display_name(feature)}: `{value:+.4f}`")
        with right:
            st.markdown("**Top negative drivers (SHAP)**")
            for feature, value in row["top_negative"]:
                st.write(f"- {feature_display_name(feature)}: `{value:+.4f}`")
        direction = row["expected_return_5d"]
        drivers = row["top_positive"] if direction > 0 else row["top_negative"]
        st.info(arabic_rationale(ticker, direction, list(drivers)), icon="💬")

    with news:
        st.dataframe(load_news(), use_container_width=True, height=480, hide_index=True)

    with record:
        st.caption(
            "Daily decisions recorded by `paper-trade` (and the GitHub Action) — "
            "timestamped before the future happens. Matured decisions show their "
            "realized 5-day outcome."
        )
        st.dataframe(track_report(load_settings()), use_container_width=True, height=260, hide_index=True)
        st.dataframe(load_decisions(), use_container_width=True, height=380)


if __name__ == "__main__":
    main()
