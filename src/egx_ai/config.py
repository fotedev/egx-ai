"""Project paths and settings loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
PRICES_DIR = DATA_DIR / "prices"
PROCESSED_DIR = DATA_DIR / "processed"
NEWS_DIR = DATA_DIR / "news"
NEWS_PATH = NEWS_DIR / "news.jsonl"
DECISIONS_DIR = DATA_DIR / "decisions"
DECISIONS_PATH = DECISIONS_DIR / "decisions.jsonl"
REPORTS_DIR = PROJECT_ROOT / "reports"
SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"


def load_settings() -> dict[str, Any]:
    with SETTINGS_PATH.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def ensure_dirs() -> None:
    for path in (PRICES_DIR, PROCESSED_DIR, NEWS_DIR, DECISIONS_DIR, REPORTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
