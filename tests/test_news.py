"""Dedupe and WordPress-JSON mapping for the news collector (no network)."""

from egx_ai.data.news import _map_wpjson_posts, filter_new, strip_html

WPJSON_PAYLOAD = [
    {
        "link": "https://amwalalghad.com/2026/11/28/stock-moves/",
        "date_gmt": "2026-11-28T08:30:00",
        "title": {"rendered": "<h2>أسهم البورصة ترتفع</h2>"},
        "excerpt": {"rendered": "<p>ارتفاع <strong>مؤشر EGX30</strong>&nbsp;بنسبة 1%.</p>"},
    }
]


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


def test_strip_html():
    assert strip_html("<p>ارتفاع <strong>مؤشر</strong>&nbsp;EGX30.</p>") == "ارتفاع مؤشر EGX30."


def test_wpjson_items_mapping():
    items = _map_wpjson_posts(WPJSON_PAYLOAD, "amwalalghad_egx")
    assert len(items) == 1
    item = items[0]
    assert item["title"] == "أسهم البورصة ترتفع"
    assert item["url"].endswith("stock-moves/")
    assert item["published_at_utc"] == "2026-11-28T08:30:00"
    assert item["summary"] == "ارتفاع مؤشر EGX30 بنسبة 1%."
    assert item["published_source"] == "wpjson_date_gmt"
