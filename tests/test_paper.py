"""Paper-trading record helpers (no network)."""

import json

import numpy as np
import pandas as pd
import pytest

import egx_ai.paper as paper
from egx_ai.paper import build_decision_record, read_decision_dates, track_report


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


def test_track_report_matured_math(tmp_path, monkeypatch):
    """A matured decision's realized return is the recorded weights' return over
    the next `horizon_days` trading days; pending rows stay pending."""
    idx = pd.bdate_range("2026-01-01", periods=30)
    matrix = pd.DataFrame(
        {"A.CA": np.linspace(100, 110, 30), "B.CA": np.linspace(50, 52, 30)}, index=idx
    )
    monkeypatch.setattr(paper, "load_close_matrix", lambda settings=None: matrix)
    decisions_path = tmp_path / "decisions.jsonl"
    decision_date = idx[10].date().isoformat()
    decisions_path.write_text(
        json.dumps(
            {
                "date": decision_date,
                "expected_returns_5d": {"A.CA": 0.05, "B.CA": 0.01},
                "weights": {"A.CA": 1.0, "B.CA": 0.0},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(paper, "DECISIONS_PATH", decisions_path)
    settings = {"model": {"horizon_days": 5}}

    report = track_report(settings)
    assert len(report) == 1
    row = report.iloc[0]
    start = idx[10]
    end = idx[15]
    expected_port = matrix.loc[end, "A.CA"] / matrix.loc[start, "A.CA"] - 1.0  # 100% weight on A
    expected_basket = (matrix.loc[end] / matrix.loc[start]).mean() - 1.0
    assert row["realized_port_5d"] == pytest.approx(expected_port, abs=5e-7)  # report rounds to 6dp
    assert row["realized_basket_5d"] == pytest.approx(expected_basket, abs=5e-7)
    assert bool(row["sign_hit"])
    assert row["cumulative"] == pytest.approx(1.0 + expected_port, abs=5e-7)
    assert row["status"] == "matured"


def test_track_report_pending_window(tmp_path, monkeypatch):
    idx = pd.bdate_range("2026-01-01", periods=10)
    matrix = pd.DataFrame({"A.CA": np.linspace(100, 101, 10)}, index=idx)
    monkeypatch.setattr(paper, "load_close_matrix", lambda settings=None: matrix)
    decisions_path = tmp_path / "decisions.jsonl"
    decisions_path.write_text(
        json.dumps(
            {"date": idx[-1].date().isoformat(), "expected_returns_5d": {"A.CA": 0.02}, "weights": {"A.CA": 1.0}}
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(paper, "DECISIONS_PATH", decisions_path)
    report = track_report({"model": {"horizon_days": 5}})
    assert report.iloc[0]["status"] == "pending"
    assert report.iloc[0]["expected_port_5d"] == pytest.approx(0.02)
