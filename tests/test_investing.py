"""Parser tests for the investing.com accumulator (no network)."""

import pandas as pd
import pytest

from egx_ai.data.investing import accumulate, parse_investing_table

FIXTURE = """
<html><body><table>
<tr><th>Date</th><th>Price</th><th>Open</th><th>High</th><th>Low</th><th>Change %</th></tr>
<tr><td>Nov 26, 2026</td><td>24.907</td><td>24.897</td><td>24.907</td><td>24.897</td><td>+0.04%</td></tr>
<tr><td>Nov 25, 2026</td><td>24.896</td><td>24.818</td><td>24.896</td><td>24.818</td><td>+0.31%</td></tr>
<tr><td>Nov 24, 2026</td><td>24.818</td><td>24.857</td><td>24.857</td><td>24.818</td><td>-0.16%</td></tr>
<tr><td>Dec 01, 2026</td><td>50,311.78</td><td>50,538.66</td><td>50,599.57</td><td>50,068.13</td><td>-0.45%</td></tr>
<tr><td>garbage row</td><td>not-a-number</td></tr>
</table></body></html>
"""


def test_parse_investing_table():
    frame = parse_investing_table(FIXTURE, "egypt-3-month-bond-yield")
    assert frame is not None
    assert len(frame) == 4  # garbage row skipped, thousands separator handled
    assert frame.index[0] == pd.Timestamp("2026-11-24")  # sorted oldest first
    assert frame.index[-1] == pd.Timestamp("2026-12-01")
    assert frame.loc["2026-11-26", "price"] == pytest.approx(24.907)
    assert frame.loc["2026-12-01", "price"] == pytest.approx(50311.78)  # thousands separator


def test_accumulate_keeps_newest_per_date():
    existing = pd.DataFrame({"price": [25.0]}, index=pd.DatetimeIndex(["2026-11-25"]))
    fresh = pd.DataFrame(
        {"price": [24.896, 24.907]}, index=pd.DatetimeIndex(["2026-11-25", "2026-11-26"])
    )
    merged = accumulate(existing, fresh)
    assert len(merged) == 2  # 25th kept from fresh (newest snapshot wins)
    assert merged.loc["2026-11-25", "price"] == pytest.approx(24.896)
