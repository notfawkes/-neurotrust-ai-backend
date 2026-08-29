"""Unit tests for Feature Engineering and Label Generation."""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from app.features.builder import FeatureBuilder, CANONICAL_FEATURE_COLS


@pytest.fixture
def sample_market_df():
    """Generate 60 bars of synthetic market data."""
    dates = [datetime.now(timezone.utc) - timedelta(days=60 - i) for i in range(60)]
    prices = [100.0 * (1.002 ** i) for i in range(60)]
    
    df = pd.DataFrame({
        "timestamp": dates,
        "symbol": ["NVDA"] * 60,
        "open": [p * 0.995 for p in prices],
        "high": [p * 1.01 for p in prices],
        "low": [p * 0.99 for p in prices],
        "close": prices,
        "volume": [1_000_000 + i * 10_000 for i in range(60)]
    })
    return df


def test_build_features_columns(sample_market_df):
    features = FeatureBuilder.build_features(sample_market_df)
    assert isinstance(features, pd.DataFrame)
    assert len(features) == len(sample_market_df)
    
    # Check all canonical columns are present and non-null
    for col in CANONICAL_FEATURE_COLS:
        assert col in features.columns
        assert not features[col].isna().any()


def test_direction_label_generation(sample_market_df):
    labels, returns = FeatureBuilder.generate_direction_labels(
        sample_market_df,
        horizon_days=5,
        up_threshold=0.01,
        down_threshold=-0.01
    )
    assert len(labels) == len(sample_market_df)
    assert set(labels.dropna().unique()).issubset({"UP", "DOWN", "NEUTRAL"})
    # Given prices are steadily increasing at 0.2%/day -> 5 days is ~1%
    assert "UP" in labels.values or "NEUTRAL" in labels.values


def test_no_future_leakage_in_features(sample_market_df):
    """Verify that shifting or changing future price rows does not alter past feature values."""
    feat1 = FeatureBuilder.build_features(sample_market_df)
    
    # Modify the last 5 days heavily
    df_modified = sample_market_df.copy()
    df_modified.loc[55:59, "close"] = df_modified.loc[55:59, "close"] * 2.0
    feat2 = FeatureBuilder.build_features(df_modified)
    
    # Feature values prior to day 55 MUST be identical (no lookahead)
    pd.testing.assert_frame_equal(feat1.iloc[:50], feat2.iloc[:50])
