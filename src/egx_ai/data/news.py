"""Collect EGX-relevant news headlines with precise UTC timestamps.

Headlines land in data/news/news.jsonl (committed) so the Arabic-language
dataset accumulates from day one; duplicates are removed by URL. Two feed
types are supported: RSS (feedparser) and WordPress REST JSON (`wpjson`),
used where a site's RSS is broken but its wp-json API is open.
"""

from __future__ import annotations

import html as html_module
import json
import logging
import re
from datetime import datetime, timezone

import feedparser
import requests

from egx_ai.config import NEWS_PATH, ensure_dirs, load_settings

LOGGER = logging.getLogger(__name__)

REQUEST_HEADERS = {"User-Agent": "egx-ai-news-collector/0.1 (educational research)"}
SUMMARY_MAX_CHARS = 500

_TAG_RE = re.compile(r"<[^>]+>")


def strip_html(text: str) -> str:
    cleaned = html_module.unescape(_TAG_RE.sub("", text or ""))
    return cleaned.replace("\xa0", " ").strip()


def filter_new(items: list[dict], seen_urls: set[str]) -> list[dict]:
    """Keep only items whose URL was never seen; updates seen_urls in place."""
    kept = []
    for item in items:
        if item["url"] and item["url"] not in seen_urls:
            seen_urls.add(item["url"])
            kept.append(item)
    return kept


def read_seen_urls() -> set[str]:
    """URLs already recorded in news.jsonl; malformed lines are skipped."""
    seen: set[str] = set()
    if not NEWS_PATH.exists():
        return seen
    with NEWS_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    seen.add(json.loads(line)["url"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return seen


def append_items(items: list[dict]) -> None:
    ensure_dirs()
    with NEWS_PATH.open("a", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")


def _map_wpjson_posts(posts: list[dict], source: str) -> list[dict]:
    """Map WordPress REST post objects to the record schema (pure, testable)."""
    items = []
    fetched_at = datetime.now(timezone.utc).isoformat()
    for post in posts:
        title = strip_html(post.get("title", {}).get("rendered", ""))
        link = post.get("link")
        if not title or not link:
            continue
        summary = strip_html(post.get("excerpt", {}).get("rendered", ""))
        items.append(
            {
                "published_at_utc": post.get("date_gmt"),
                "published_source": "wpjson_date_gmt",
                "fetched_at_utc": fetched_at,
                "source": source,
                "title": title,
                "url": link,
                "summary": summary[:SUMMARY_MAX_CHARS],
                "matched_keywords": [],
            }
        )
    return items


def _wpjson_items(url: str, source: str) -> tuple[list[dict], int]:
    """Fetch a WordPress REST posts endpoint and map it to the record schema."""
    response = requests.get(url, headers=REQUEST_HEADERS, timeout=30)
    response.raise_for_status()
    posts = response.json()
    return _map_wpjson_posts(posts, source), len(posts)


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

    seen_urls = read_seen_urls()
    fetched_at = datetime.now(timezone.utc).isoformat()
    items: list[dict] = []
    feed_stats: dict[str, int] = {}
    for feed in feeds:
        keywords_matched: list[list[str]] = []
        if feed.get("type") == "wpjson":
            try:
                feed_items, count = _wpjson_items(feed["url"], feed["name"])
                for item in feed_items:
                    item["matched_keywords"] = [
                        kw for kw in keywords if kw in f"{item['title']} {item['summary']}"
                    ]
                items.extend(feed_items)
                feed_stats[feed["name"]] = count
            except Exception as exc:
                LOGGER.warning("wpjson feed %s failed: %s", feed["name"], exc)
                feed_stats[feed["name"]] = 0
            continue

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
        append_items(new_items)

    LOGGER.info("collected %d new items; per-feed candidates: %s", len(new_items), feed_stats)
    return {"new_items": len(new_items), "feeds": feed_stats}
