"""Explainability tests: SHAP mechanics and Arabic rationales (no network)."""

import numpy as np
import pandas as pd
import pytest

from egx_ai.explain import FEATURE_AR, arabic_rationale, explain_tickers
from egx_ai.features import FEATURES, TARGET, feature_columns
from egx_ai.model import trained_model_at


def _synthetic_dataset(n_dates=800, tickers=("A.CA", "B.CA"), seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_dates)
    frames = []
    for ticker in tickers:
        frame = pd.DataFrame(
            rng.normal(0, 0.02, (n_dates, len(FEATURES))), index=dates, columns=FEATURES
        )
        frame["ticker"] = ticker
        frame[TARGET] = rng.normal(0, 0.03, n_dates)
        frames.append(frame.reset_index(names="date"))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def dataset():
    return _synthetic_dataset()


def test_shap_contributions_sum_to_prediction(dataset):
    """LightGBM pred_contrib: sum(SHAP) + base == prediction."""
    settings = {"model": {"horizon_days": 5, "lgbm": {"n_estimators": 60, "learning_rate": 0.1,
                                                     "num_leaves": 15, "min_child_samples": 20,
                                                     "subsample": 1.0, "colsample_bytree": 1.0}}}
    asof = dataset["date"].unique()[700]
    model, snapshot = trained_model_at(asof, dataset, settings)
    cols = feature_columns(dataset)
    contrib = model.predict(snapshot[cols], pred_contrib=True)
    preds = model.predict(snapshot[cols])
    assert np.allclose(contrib[:, :-1].sum(axis=1) + contrib[:, -1], preds, atol=1e-6)


def test_explain_tickers_shape(dataset):
    settings = {"model": {"horizon_days": 5, "lgbm": {"n_estimators": 60, "learning_rate": 0.1,
                                                     "num_leaves": 15, "min_child_samples": 20,
                                                     "subsample": 1.0, "colsample_bytree": 1.0}}}
    asof = dataset["date"].unique()[700]
    explanations = explain_tickers(asof, dataset, settings)
    assert set(explanations["ticker"]) == {"A.CA", "B.CA"}
    for _, row in explanations.iterrows():
        assert row["top_positive"] or row["top_negative"]  # at least one driver exists


def test_arabic_rationale_positive():
    drivers = [("ret_21d", 0.02), ("rsi_14", 0.01)]
    text = arabic_rationale("COMI.CA", 0.03, drivers)
    assert "زوّدنا" in text
    assert "COMI.CA" in text
    assert FEATURE_AR["ret_21d"] in text


def test_arabic_rationale_negative():
    drivers = [("vol_ratio", -0.015)]
    text = arabic_rationale("EAST.CA", -0.01, drivers)
    assert "قلّلنا" in text
    assert FEATURE_AR["vol_ratio"] in text
