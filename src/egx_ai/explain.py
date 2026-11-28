"""Explainability: SHAP feature attributions and Arabic decision rationales.

SHAP values come from LightGBM's native pred_contrib (C++ TreeExplainer) — no
extra dependency. Arabic rationales are deterministic templates built from the
top contributing features (no LLM/API key needed).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from egx_ai.features import feature_columns
from egx_ai.model import trained_model_at

LOGGER = logging.getLogger(__name__)

# Arabic display names for features (app UI content)
FEATURE_AR = {
    "ret_1d": "العائد اليومي",
    "ret_5d": "الزخم قصير المدى (5 أيام)",
    "ret_21d": "الزخم خلال 21 يوم",
    "ret_63d": "الزخم الربع سنوي",
    "rsi_14": "مؤشر القوة النسبية RSI",
    "macd_hist": "زخم MACD",
    "vol_20": "التقلب قصير المدى",
    "vol_60": "التقلب متوسط المدى",
    "vol_ratio": "نسبة التقلب (نظام المخاطرة)",
    "volume_ratio_20": "نشاط التداول مقارنة بالمتوسط",
    "sma_50_ratio": "المسافة عن متوسط 50 يوم",
    "sma_200_ratio": "المسافة عن متوسط 200 يوم",
    "usd_ret_1d": "تحرك الدولار اليومي",
    "usd_ret_21d": "تحرك الدولار خلال 21 يوم",
    "gold_ret_21d": "تحرك الذهب خلال 21 يوم",
    "basket_rel_5d": "الأداء مقارنة بالسوق (5 أيام)",
    "basket_rel_21d": "الأداء مقارنة بالسوق (21 يوم)",
    "sector_excess_21d": "الأداء مقارنة بالقطاع",
}


def feature_display_name(feature: str) -> str:
    """Arabic display name for a feature; sector one-hots get a generic label."""
    if feature in FEATURE_AR:
        return FEATURE_AR[feature]
    if feature.startswith("sector_"):
        return f"قطاع {feature.removeprefix('sector_')}"
    return feature


def explain_tickers(asof: pd.Timestamp, dataset: pd.DataFrame, settings: dict, top_n: int = 3) -> pd.DataFrame:
    """Per ticker: expected return plus the strongest positive/negative SHAP drivers.

    pred_contrib returns one row per prediction: the first n_features columns are
    SHAP contributions and the last column is the base (expected) value.
    """
    model, snapshot = trained_model_at(asof, dataset, settings)
    cols = feature_columns(dataset)
    contrib = model.predict(snapshot[cols], pred_contrib=True)
    preds = model.predict(snapshot[cols])
    base = contrib[:, -1]
    shap = contrib[:, :-1]

    rows = []
    for i, ticker in enumerate(snapshot["ticker"].values):
        ranked = sorted(zip(cols, shap[i]), key=lambda fv: -abs(fv[1]))
        rows.append(
            {
                "ticker": ticker,
                "expected_return_5d": float(preds[i]),
                "shap_base": float(base[i]),
                "top_positive": [(f, float(v)) for f, v in ranked if v > 0][:top_n],
                "top_negative": [(f, float(v)) for f, v in ranked if v < 0][:top_n],
            }
        )
    return pd.DataFrame(rows)


def arabic_rationale(ticker: str, direction: float, shap_top: list[tuple[str, float]]) -> str:
    """Deterministic Arabic explanation naming the top contributing features."""
    verb = "زوّدنا" if direction > 0 else "قلّلنا"
    if not shap_top:
        return f"{verb} وزن {ticker} بناءً على الإشارات الإجمالية للموديل."
    parts = [f"{feature_display_name(f)} (تأثير {v:+.4f})" for f, v in shap_top]
    return f"{verb} وزن {ticker} أساساً بسبب: " + "، ".join(parts) + "."
