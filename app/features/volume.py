"""Volume dynamics and liquidity pressure features."""

import numpy as np
import pandas as pd


def compute_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute volume SMA, relative volume ratio, and volume percentage changes."""
    res = pd.DataFrame(index=df.index)
    volume = df["volume"].astype(float)

    # 20-day Volume Moving Average
    res["volume_sma_20"] = volume.rolling(window=20, min_periods=5).mean()

    # Relative Volume Ratio (Current volume / 20D average)
    res["volume_ratio"] = volume / res["volume_sma_20"].replace(0, np.nan)

    # 1-day Volume Change Percentage
    res["volume_change_pct"] = volume.pct_change(1)

    return res
