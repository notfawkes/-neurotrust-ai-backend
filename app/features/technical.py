"""Technical indicator feature computations."""

import numpy as np
import pandas as pd


def compute_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute moving averages (SMA/EMA), RSI, MACD, and ATR indicators."""
    res = pd.DataFrame(index=df.index)
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Moving averages
    res["sma_20"] = close.rolling(window=20, min_periods=5).mean()
    res["sma_50"] = close.rolling(window=50, min_periods=10).mean()
    res["sma_200"] = close.rolling(window=200, min_periods=20).mean()
    res["ema_20"] = close.ewm(span=20, adjust=False).mean()
    res["ema_50"] = close.ewm(span=50, adjust=False).mean()

    # RSI (14 period)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(com=13, adjust=False).mean()
    avg_loss = loss.ewm(com=13, adjust=False).mean()
    rs = avg_gain / (avg_loss.replace(0, np.nan))
    res["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))
    res["rsi_14"] = res["rsi_14"].fillna(50.0)

    # MACD (12, 26, 9)
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    res["macd"] = ema_12 - ema_26
    res["macd_signal"] = res["macd"].ewm(span=9, adjust=False).mean()
    res["macd_hist"] = res["macd"] - res["macd_signal"]

    # ATR (14 period)
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    res["atr_14"] = true_range.rolling(window=14, min_periods=1).mean()

    return res
