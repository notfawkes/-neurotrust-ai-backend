"""Historical realized volatility and ATR dispersion features."""

import numpy as np
import pandas as pd


def compute_volatility_features(df: pd.DataFrame, tech_features: pd.DataFrame) -> pd.DataFrame:
    """Compute rolling annualized volatility (5D, 10D, 20D, 30D), ATR percentage, and vol changes."""
    res = pd.DataFrame(index=df.index)
    close = df["close"]
    log_returns = np.log(close / close.shift(1).replace(0, np.nan))

    # Rolling annualized volatility (assuming 252 trading days per year)
    ann_factor = np.sqrt(252)
    res["volatility_5d"] = log_returns.rolling(window=5, min_periods=3).std() * ann_factor
    res["volatility_10d"] = log_returns.rolling(window=10, min_periods=5).std() * ann_factor
    res["volatility_20d"] = log_returns.rolling(window=20, min_periods=10).std() * ann_factor
    res["volatility_30d"] = log_returns.rolling(window=30, min_periods=15).std() * ann_factor

    # ATR percentage (Normalized ATR relative to current stock price)
    if "atr_14" in tech_features.columns:
        res["atr_pct"] = tech_features["atr_14"] / close.replace(0, np.nan)
    else:
        res["atr_pct"] = 0.0

    # Volatility term structure change / momentum
    res["volatility_change"] = res["volatility_5d"] - res["volatility_20d"]
    res["volatility_ratio"] = res["volatility_5d"] / res["volatility_20d"].replace(0, np.nan)

    return res
