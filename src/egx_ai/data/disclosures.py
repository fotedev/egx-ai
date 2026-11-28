"""Official EGX disclosure metadata, accumulated via the r.jina.ai rendering proxy.

egx.com.eg resets plain HTTP clients and serves empty JS shells to impersonated
browsers (verified 2026-11-28: curl_cffi/chrome -> 200 with an empty body). The
only verified rendering path is the jina reader on the plain listing URL (~10
latest items per run). Detail pages do not render (query-string URLs), so body
text/PDF fetch is a Playwright roadmap item — this layer accumulates the
disclosure *metadata* stream: who, what, when.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone

import requests

from egx_ai.config import load_settings
from egx_ai.data.news import append_items, read_seen_urls

LOGGER = logging.getLogger(__name__)

JINA_READER = "https://r.jina.ai/"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36"

DISCLOSURE_RE = re.compile(
    r"\[([^\]]+)\]\(https://www\.egx\.com\.eg/en/NewsDetails\.aspx\?NewsID=(\d+)\)\s*(\d{2}/\d{2}/\d{4})"
)


def parse_listing_markdown(markdown: str) -> list[dict]:
    """Extract (title, news_id, date) triples from the rendered listing."""
    items = []
    for title, news_id, date_str in DISCLOSURE_RE.findall(markdown):
        day, month, year = date_str.split("/")
        items.append(
            {
                "published_at_utc": datetime(
                    int(year), int(month), int(day), tzinfo=timezone.utc
                ).isoformat(),
                "published_source": "listing_date",
                "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                "source": "egx_disclosure",
                "title": title.strip(),
                "url": f"https://www.egx.com.eg/en/NewsDetails.aspx?NewsID={news_id}",
                "summary": "",
                "matched_keywords": [],
            }
        )
    return items


def collect_disclosures(settings: dict | None = None) -> dict:
    settings = settings or load_settings()
    listing_url = settings["disclosures"]["listing_url"]
    markdown = ""
    try:
        resp = requests.get(JINA_READER + listing_url, headers={"User-Agent": USER_AGENT}, timeout=90)
        resp.raise_for_status()
        markdown = resp.text
    except Exception as exc:
        LOGGER.warning("EGX disclosure listing render failed: %s", exc)
        return {"new_items": 0, "found": 0}

    items = parse_listing_markdown(markdown)
    seen = read_seen_urls()
    from egx_ai.data.news import filter_new

    new_items = filter_new(items, seen)
    if new_items:
        append_items(new_items)
    LOGGER.info("disclosures: %d found, %d new", len(items), len(new_items))
    return {"new_items": len(new_items), "found": len(items)}
