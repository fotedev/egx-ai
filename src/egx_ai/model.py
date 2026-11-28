"""LightGBM signal layer with walk-forward validation and naive-baseline honesty checks."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr
from sklearn.model_selection import TimeSeriesSplit

from egx_ai.features import TARGET, feature_columns

LOGGER = logging.getLogger(__name__)

MIN_TRAIN_ROWS = 1000


def _lgbm_params(settings: dict) -> dict:
    cfg = settings["model"]["lgbm"]
    return {
        "objective": "regression",
        "n_estimators": cfg["n_estimators"],
        "learning_rate": cfg["learning_rate"],
        "num_leaves": cfg["num_leaves"],
        "min_child_samples": cfg["min_child_samples"],
        "subsample": cfg["subsample"],
        "subsample_freq": 1,
        "colsample_bytree": cfg["colsample_bytree"],
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }


def walk_forward_scores(dataset: pd.DataFrame, settings: dict, n_splits: int = 5) -> dict:
    """Expanding-window CV with a gap equal to the horizon so train labels never
    overlap the test rows. The naive baseline ("tomorrow = today": the forward
    5-day return equals the past 5-day return) is always reported next to the
    model, per the project's honesty rules."""
    horizon = settings["model"]["horizon_days"]
    df = dataset.dropna(subset=[TARGET]).sort_values(["date", "ticker"]).reset_index(drop=True)
    cols = feature_columns(df)
    X, y = df[cols], df[TARGET]
    preds = pd.Series(np.nan, index=df.index)
    for train_idx, test_idx in TimeSeriesSplit(n_splits=n_splits, gap=horizon).split(X):
        model = LGBMRegressor(**_lgbm_params(settings))
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds.iloc[test_idx] = model.predict(X.iloc[test_idx])

    mask = preds.notna()
    actual = y[mask]
    model_pred = preds[mask]
    naive_pred = df["ret_5d"][mask]  # past 5-day return as the naive forecast
    return {
        "mae": float((actual - model_pred).abs().mean()),
        "mae_naive": float((actual - naive_pred).abs().mean()),
        "direction_acc": float(((model_pred > 0) == (actual > 0)).mean()),
        "ic": float(spearmanr(model_pred, actual)[0]),
        "rows": int(mask.sum()),
    }


def trained_model_at(asof: pd.Timestamp, dataset: pd.DataFrame, settings: dict) -> tuple[LGBMRegressor, pd.DataFrame]:
    """Train on all labeled rows strictly before asof and return (model, snapshot),
    where snapshot holds each ticker's latest feature row <= asof."""
    asof = pd.Timestamp(asof)
    past = dataset[dataset["date"] < asof].dropna(subset=[TARGET])
    if len(past) < MIN_TRAIN_ROWS:
        raise ValueError(
            f"Only {len(past)} labeled training rows before {asof.date()}; "
            "increase history_years in config/settings.yaml."
        )
    cols = feature_columns(dataset)
    train = past.dropna(subset=cols)
    model = LGBMRegressor(**_lgbm_params(settings))
    model.fit(train[cols], train[TARGET])

    snapshot = dataset[dataset["date"] <= asof].sort_values("date").groupby("ticker").tail(1)
    return model, snapshot


def expected_returns_at(asof: pd.Timestamp, dataset: pd.DataFrame, settings: dict) -> pd.Series:
    """Train on all labeled rows strictly before asof; predict one 5-day expected
    return per ticker from its latest available feature row <= asof."""
    model, snapshot = trained_model_at(asof, dataset, settings)
    preds = model.predict(snapshot[feature_columns(dataset)])
    return pd.Series(preds, index=snapshot["ticker"].values)
