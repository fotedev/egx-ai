"""Collect EGX-relevant news headlines with precise UTC timestamps.

Headlines land in data/news/news.jsonl (committed) so the Arabic-language
dataset accumulates from day one; duplicates are removed by URL.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

import feedparser
import requests

from egx_ai.config import NEWS_PATH, ensure_dirs, load_settings

LOGGER = logging.getLogger(__name__)

REQUEST_HEADERS = {"User-Agent": "egx-ai-news-collector/0.1 (educational research)"}
SUMMARY_MAX_CHARS = 500


def filter_new(items: list[dict], seen_urls: set[str]) -> list[dict]:
    """Keep only items whose URL was never seen; updates seen_urls in place."""
    kept = []
    for item in items:
        if item["url"] and item["url"] not in seen_urls:
            seen_urls.add(item["url"])
            kept.append(item)
    return kept


def _fetch(url: str) -> bytes | None:
    try:
        response = requests.get(url, headers=REQUEST_HEADERS, timeout=20)
        response.raise_for_status()
        return response.content
    except Exception as exc:
        LOGGER.warning("feed %s failed: %s", url, exc)
        return None


def _entry_datetime(entry) -> tuple[str | None, str]:
    for attr in ("published_parsed", "updated_parsed"):
        parsed = getattr(entry, attr, None)
        if parsed:
            return datetime(*parsed[:6], tzinfo=timezone.utc).isoformat(), attr
    return None, "missing"


def collect_news() -> dict:
    settings = load_settings()
    feeds = settings["news"]["feeds"]
    keywords = settings["news"]["keywords"]
    ensure_dirs()

    seen_urls: set[str] = set()
    if NEWS_PATH.exists():
        with NEWS_PATH.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        seen_urls.add(json.loads(line)["url"])
                    except (json.JSONDecodeError, KeyError):
                        continue

    fetched_at = datetime.now(timezone.utc).isoformat()
    items: list[dict] = []
    feed_stats: dict[str, int] = {}
    for feed in feeds:
        raw = _fetch(feed["url"])
        if raw is None:
            feed_stats[feed["name"]] = 0
            continue
        count = 0
        for entry in feedparser.parse(raw).entries:
            url = getattr(entry, "link", None)
            title = (getattr(entry, "title", "") or "").strip()
            if not url or not title:
                continue
            published, published_source = _entry_datetime(entry)
            summary = (getattr(entry, "summary", "") or "").strip()
            matched = [kw for kw in keywords if kw in f"{title} {summary}"]
            items.append(
                {
                    "published_at_utc": published,
                    "published_source": published_source,
                    "fetched_at_utc": fetched_at,
                    "source": feed["name"],
                    "title": title,
                    "url": url,
                    "summary": summary[:SUMMARY_MAX_CHARS],
                    "matched_keywords": matched,
                }
            )
            count += 1
        feed_stats[feed["name"]] = count

    new_items = filter_new(items, seen_urls)
    if new_items:
        with NEWS_PATH.open("a", encoding="utf-8") as fh:
            for item in new_items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    LOGGER.info("collected %d new items; per-feed candidates: %s", len(new_items), feed_stats)
    return {"new_items": len(new_items), "feeds": feed_stats}
