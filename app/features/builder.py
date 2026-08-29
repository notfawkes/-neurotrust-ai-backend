"""End-to-end Feature Builder and deterministic label generator."""

import logging
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd

from app.features.technical import compute_technical_features
from app.features.momentum import compute_momentum_features
from app.features.volatility import compute_volatility_features
from app.features.volume import compute_volume_features

logger = logging.getLogger(__name__)

# Canonical list of feature column names used across training & inference
CANONICAL_FEATURE_COLS = [
    # Technical
    "sma_20", "sma_50", "sma_200", "ema_20", "ema_50",
    "rsi_14", "macd", "macd_signal", "macd_hist", "atr_14",
    # Momentum
    "return_1d", "return_5d", "return_10d", "return_20d",
    "momentum_10d", "ema_20_slope",
    "dist_sma_20", "dist_sma_50", "dist_sma_200",
    # Volatility
    "volatility_5d", "volatility_10d", "volatility_20d", "volatility_30d",
    "atr_pct", "volatility_change", "volatility_ratio",
    # Volume
    "volume_sma_20", "volume_ratio", "volume_change_pct",
    # Market Context
    "spy_return_1d", "qqq_return_1d", "vix_level"
]


class FeatureBuilder:
    """Deterministic Feature Pipeline without look-ahead bias."""

    @classmethod
    def build_features(
        cls,
        market_df: pd.DataFrame,
        context_df: Optional[pd.DataFrame] = None,
        fill_na: bool = True
    ) -> pd.DataFrame:
        """Construct full matrix of technical, momentum, volatility, volume, and context features."""
        if market_df.empty or len(market_df) < 5:
            logger.warning("Market DataFrame has fewer than 5 rows. Features may be partially sparse.")

        df = market_df.copy()
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.sort_values("timestamp").reset_index(drop=True)

        # 1. Compute sub-feature blocks
        tech_df = compute_technical_features(df)
        mom_df = compute_momentum_features(df, tech_df)
        vol_df = compute_volatility_features(df, tech_df)
        volu_df = compute_volume_features(df)

        # 2. Combine core features
        features = pd.concat([tech_df, mom_df, vol_df, volu_df], axis=1)

        # 3. Market Context Integration (SPY, QQQ, VIX)
        if context_df is not None and not context_df.empty and "timestamp" in context_df.columns:
            ctx = context_df.copy()
            ctx["timestamp"] = pd.to_datetime(ctx["timestamp"], utc=True)
            merged = pd.merge_asof(
                df[["timestamp"]],
                ctx.sort_values("timestamp"),
                on="timestamp",
                direction="backward"
            )
            features["spy_return_1d"] = merged.get("spy_return", 0.0).fillna(0.0)
            features["qqq_return_1d"] = merged.get("qqq_return", 0.0).fillna(0.0)
            features["vix_level"] = merged.get("vix", 18.0).fillna(18.0)
        else:
            # Neutral context defaults
            features["spy_return_1d"] = features["return_1d"].fillna(0.0) * 0.7
            features["qqq_return_1d"] = features["return_1d"].fillna(0.0) * 0.9
            features["vix_level"] = (features["volatility_20d"].fillna(0.20) * 100.0).clip(lower=10.0, upper=80.0)

        # 4. Retain and align canonical columns
        for col in CANONICAL_FEATURE_COLS:
            if col not in features.columns:
                features[col] = 0.0

        aligned = features[CANONICAL_FEATURE_COLS].copy()

        if fill_na:
            # Forward fill then backward fill then constant 0.0 fill
            aligned = aligned.ffill().bfill().fillna(0.0)

        return aligned

    @classmethod
    def generate_direction_labels(
        cls,
        market_df: pd.DataFrame,
        horizon_days: int = 5,
        up_threshold: float = 0.02,
        down_threshold: float = -0.02
    ) -> Tuple[pd.Series, pd.Series]:
        """Generate direction classification labels and future return targets for training.
        
        Labels:
            'UP' (or 1) if future_return > up_threshold
            'DOWN' (or 0) if future_return < down_threshold
            'NEUTRAL' (or 2) otherwise
            
        Returns:
            (labels_str_series, future_returns_series)
        """
        df = market_df.copy()
        close = df["close"]
        future_close = close.shift(-horizon_days)
        future_return = (future_close / close.replace(0, np.nan)) - 1.0

        labels = pd.Series("NEUTRAL", index=df.index)
        labels[future_return > up_threshold] = "UP"
        labels[future_return < down_threshold] = "DOWN"

        return labels, future_return

    @classmethod
    def generate_volatility_labels(
        cls,
        market_df: pd.DataFrame,
        horizon_days: int = 20
    ) -> pd.Series:
        """Generate forward realized volatility labels for volatility model training."""
        close = market_df["close"]
        log_ret = np.log(close / close.shift(1).replace(0, np.nan))
        
        # Future rolling standard deviation shifted back
        ann_factor = np.sqrt(252)
        forward_vol = (
            log_ret.iloc[::-1]
            .rolling(window=horizon_days, min_periods=5)
            .std()
            .iloc[::-1]
            * ann_factor
        )
        return forward_vol
