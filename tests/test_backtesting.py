"""Unit tests for Backtesting Engine and Walk-Forward Validation."""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from app.backtesting.engine import BacktestEngine
from app.backtesting.walk_forward import WalkForwardValidator


@pytest.fixture
def historical_market_series():
    """Generate 200 bars of historical daily data with realistic cyclical volatility."""
    dates = [datetime.now(timezone.utc) - timedelta(days=200 - i) for i in range(200)]
    prices = [100.0 * (1.0 + 0.002 * i + 0.08 * np.sin(i / 5.0)) for i in range(200)]
    
    df = pd.DataFrame({
        "timestamp": dates,
        "symbol": ["NVDA"] * 200,
        "open": [p * 0.995 for p in prices],
        "high": [p * 1.01 for p in prices],
        "low": [p * 0.99 for p in prices],
        "close": prices,
        "volume": [5_000_000 for _ in range(200)]
    })
    return df


def test_backtest_engine_simulation(historical_market_series):
    engine = BacktestEngine(initial_capital=100_000.0)
    result = engine.run(historical_market_series, symbol="NVDA", warmup_bars=40)
    
    assert result.symbol == "NVDA"
    assert result.initial_capital == 100_000.0
    assert result.final_capital > 0.0
    assert len(result.equity_curve) > 0
    assert result.metrics.win_rate >= 0.0
    assert result.metrics.max_drawdown <= 0.0


def test_walk_forward_evaluation(historical_market_series):
    validator = WalkForwardValidator(train_window_size=100, test_window_size=30, step_size=30)
    wf_res = validator.evaluate(historical_market_series, symbol="NVDA")
    
    assert wf_res.num_windows >= 2
    assert wf_res.evaluated_windows == wf_res.num_windows
    assert len(wf_res.windows) == wf_res.num_windows
    for w in wf_res.windows:
        assert w.train_samples == 100
        assert w.test_samples == 30


def test_walk_forward_skips_single_class_training_window():
    """Regression test: Walk-forward must skip windows with fewer than 2 target classes instead of crashing."""
    dates = [datetime.now(timezone.utc) - timedelta(days=200 - i) for i in range(200)]
    # Flat price trajectory where all returns are ~0% -> 100% NEUTRAL labels
    prices = [100.0 * (1.0 + 0.00001 * i) for i in range(200)]
    
    flat_df = pd.DataFrame({
        "timestamp": dates,
        "symbol": ["FLAT"] * 200,
        "open": prices,
        "high": prices,
        "low": prices,
        "close": prices,
        "volume": [1_000_000 for _ in range(200)]
    })

    validator = WalkForwardValidator(train_window_size=100, test_window_size=30, step_size=30)
    wf_res = validator.evaluate(flat_df, symbol="FLAT")

    assert wf_res.total_windows >= 2
    assert wf_res.skipped_windows == wf_res.total_windows
    assert wf_res.evaluated_windows == 0
    assert len(wf_res.windows) == 0
    assert len(wf_res.skipped) == wf_res.skipped_windows
    assert len(wf_res.skip_reasons) == wf_res.skipped_windows

    # Verify recorded reason and available single class
    first_skip = wf_res.skipped[0]
    assert "Insufficient classes" in first_skip.reason
    assert first_skip.available_classes == ["NEUTRAL"]
