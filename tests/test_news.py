"""Dedupe logic for the news collector (no network)."""

from egx_ai.data.news import filter_new


def test_filter_new_dedupes_by_url():
    seen = {"https://a/1"}
    items = [
        {"url": "https://a/1", "title": "old"},
        {"url": "https://a/2", "title": "new"},
        {"url": "https://a/2", "title": "dup"},
    ]
    kept = filter_new(items, seen)
    assert [item["url"] for item in kept] == ["https://a/2"]
    assert seen == {"https://a/1", "https://a/2"}
