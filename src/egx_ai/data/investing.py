"""Investing.com public historical-table accumulator (verified scrapeable).

Their private date-range/CSV APIs are Cloudflare-protected and change often;
the public historical-data page reliably serves the most recent daily window.
So we accumulate snapshots into our own cache — the same philosophy as the
news dataset: today's fetch is tomorrow's history.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd
import requests

LOGGER = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
}


def fetch_investing_table(slug: str) -> pd.DataFrame | None:
    """Parse the public historical-data table into {date, price}."""
    url = f"https://www.investing.com/{slug}-historical-data"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
    except Exception as exc:
        LOGGER.warning("investing.com %s fetch failed: %s", slug, exc)
        return None
    return parse_investing_table(resp.text, slug)


def parse_investing_table(html: str, slug: str = "") -> pd.DataFrame | None:
    """Parse rows like: 'Nov 26, 2026' | '24.907' | ... from the historical table."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table")
    if table is None:
        LOGGER.warning("investing.com %s: no table found", slug)
        return None
    rows = []
    for tr in table.find_all("tr")[1:]:
        cells = [c.get_text(strip=True) for c in tr.find_all("td")]
        if len(cells) < 2:
            continue
        try:
            date = pd.to_datetime(cells[0], format="%b %d, %Y")
            price = float(cells[1].replace(",", ""))
        except ValueError:
            continue
        rows.append({"date": date, "price": price})
    if not rows:
        LOGGER.warning("investing.com %s: table had no parseable rows", slug)
        return None
    return pd.DataFrame(rows).set_index("date").sort_index()


def accumulate(existing: pd.DataFrame | None, fresh: pd.DataFrame) -> pd.DataFrame:
    """Union of cached + fresh snapshots, keeping the newest value per date."""
    if existing is None or existing.empty:
        merged = fresh
    else:
        merged = pd.concat([existing, fresh])
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    return merged


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp.parquet")
    frame.to_parquet(tmp)
    os.replace(tmp, path)
