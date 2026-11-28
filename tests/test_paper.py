"""Paper-trading record helpers (no network)."""

import json

import pandas as pd

from egx_ai.paper import build_decision_record, read_decision_dates


def test_decision_record_schema():
    expected = pd.Series({"A.CA": 0.0123456, "B.CA": -0.002})
    weights = {"A.CA": 0.25, "B.CA": 0.75}
    closes = {"A.CA": 123.4567, "B.CA": 9.8765}
    record = build_decision_record(pd.Timestamp("2026-11-26"), expected, weights, closes)
    assert record["date"] == "2026-11-26"
    assert set(record) == {"date", "generated_at_utc", "expected_returns_5d", "weights", "latest_closes"}
    assert record["expected_returns_5d"]["A.CA"] == 0.012346  # rounded to 6dp
    assert record["latest_closes"]["B.CA"] == 9.8765


def test_read_decision_dates(tmp_path):
    path = tmp_path / "decisions.jsonl"
    path.write_text(
        json.dumps({"date": "2026-11-25"})
        + "\n"
        + json.dumps({"date": "2026-11-26"})
        + "\n"
        + "not-json\n"
        + json.dumps({"no_date": 1})
        + "\n",
        encoding="utf-8",
    )
    assert read_decision_dates(path) == {"2026-11-25", "2026-11-26"}
    assert read_decision_dates(tmp_path / "missing.jsonl") == set()
