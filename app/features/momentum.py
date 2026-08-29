"""Momentum and price relative distance features."""

import numpy as np
import pandas as pd


def compute_momentum_features(df: pd.DataFrame, tech_features: pd.DataFrame) -> pd.DataFrame:
    """Compute returns over multiple horizons, momentum oscillators, EMA slopes, and MA distances."""
    res = pd.DataFrame(index=df.index)
    close = df["close"]

    # Multi-horizon returns
    res["return_1d"] = close.pct_change(1)
    res["return_5d"] = close.pct_change(5)
    res["return_10d"] = close.pct_change(10)
    res["return_20d"] = close.pct_change(20)

    # Momentum (Rate of Change)
    res["momentum_10d"] = (close / close.shift(10).replace(0, np.nan)) - 1.0

    # EMA slope (5-period rate of change of EMA 20)
    if "ema_20" in tech_features.columns:
        res["ema_20_slope"] = tech_features["ema_20"].pct_change(5)
    else:
        res["ema_20_slope"] = 0.0

    # Price distance from moving averages
    if "sma_20" in tech_features.columns:
        res["dist_sma_20"] = (close - tech_features["sma_20"]) / tech_features["sma_20"].replace(0, np.nan)
    if "sma_50" in tech_features.columns:
        res["dist_sma_50"] = (close - tech_features["sma_50"]) / tech_features["sma_50"].replace(0, np.nan)
    if "sma_200" in tech_features.columns:
        res["dist_sma_200"] = (close - tech_features["sma_200"]) / tech_features["sma_200"].replace(0, np.nan)

    return res
