"""EGX disclosure-listing parser tests (fixture from a real render, no network)."""

import json

from egx_ai.data.disclosures import parse_listing_markdown

FIXTURE = """
SEARCH RESULTS (1,758) found
[Capital For Securitization 2nd Iss 12th Pro Tranche H Jun 27 FR (EGBCPSC2P12HCF) Declares Bond Dividends for Coupon No. (17)](https://www.egx.com.eg/en/NewsDetails.aspx?NewsID=298686) 26/11/2026
[Capital For Securitization 2nd Iss 12th Pro Tranche D Dec 26 FR (EGBCPSC2P12DCF) Declares Bond Dividends for Coupon No. (17)](https://www.egx.com.eg/en/NewsDetails.aspx?NewsID=298685) 26/11/2026
[Release from El Badr Investment And Development BID (BIDI.CA) Concerning the Board of Directors & the Executive Managers](https://www.egx.com.eg/en/NewsDetails.aspx?NewsID=298679) 25/11/2026
"""


def test_parse_listing_markdown():
    items = parse_listing_markdown(FIXTURE)
    assert len(items) == 3
    first = items[0]
    assert first["source"] == "egx_disclosure"
    assert first["url"].endswith("NewsID=298686")
    assert "Capital For Securitization" in first["title"]
    assert first["published_at_utc"] == "2026-11-26T00:00:00+00:00"
    assert all(item["published_source"] == "listing_date" for item in items)
    # record is JSON-serializable with the standard news schema
    json.dumps(items[0])


def test_parse_listing_ignores_other_links():
    markdown = (
        FIXTURE
        + "\n[Unrelated](https://www.egx.com.eg/en/Other.aspx?NewsID=12345) 01/01/2026\n"
    )
    assert len(parse_listing_markdown(markdown)) == 3
