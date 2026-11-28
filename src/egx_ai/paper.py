"""Daily paper-trading decision snapshot -> data/decisions/decisions.jsonl.

One record per trading date (idempotent): the model's expected returns, the
Black-Litterman weights, and the closing prices used. The committed JSONL is
the public track record — decisions are timestamped before the future happens,
so the record cannot contain hindsight.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from egx_ai.config import DECISIONS_PATH, ensure_dirs, load_settings
from egx_ai.data.prices import load_close_matrix, pull_prices
from egx_ai.features import load_dataset
from egx_ai.model import expected_returns_at
from egx_ai.portfolio import build_weights

LOGGER = logging.getLogger(__name__)


def build_decision_record(
    asof: pd.Timestamp, expected: pd.Series, weights: dict, closes: dict
) -> dict:
    return {
        "date": str(pd.Timestamp(asof).date()),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "expected_returns_5d": {k: round(float(v), 6) for k, v in expected.items()},
        "weights": {k: round(float(v), 6) for k, v in weights.items()},
        "latest_closes": {k: round(float(v), 4) for k, v in closes.items()},
    }


def read_decision_dates(path: Path) -> set[str]:
    """Dates already recorded; malformed lines are skipped."""
    dates: set[str] = set()
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    dates.add(json.loads(line)["date"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return dates


def paper_trade(settings: dict | None = None) -> dict:
    settings = settings or load_settings()
    ensure_dirs()
    pull_prices(settings.get("history_years"))
    dataset = load_dataset(settings)
    matrix = load_close_matrix(settings)

    asof = matrix.index[-1]
    date_key = str(asof.date())
    if date_key in read_decision_dates(DECISIONS_PATH):
        LOGGER.info("decision for %s already recorded; nothing appended.", date_key)
        return {"date": date_key, "appended": False}

    expected = expected_returns_at(asof, dataset, settings)
    weights = build_weights(expected, asof, settings)
    closes = {k: float(v) for k, v in matrix.loc[asof].items()}
    record = build_decision_record(asof, expected, weights, closes)

    with DECISIONS_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    LOGGER.info("decision recorded for %s.", date_key)
    return {"date": date_key, "appended": True, "weights": weights}
