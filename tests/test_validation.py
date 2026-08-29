"""Unit tests for Market and Options Data Validation."""

import pytest
from datetime import datetime, timezone, timedelta
from app.data.models.market import MarketData
from app.data.models.options import OptionsData
from app.data.validators.market import MarketValidator


def test_validate_valid_market_bars():
    ts = datetime.now(timezone.utc)
    bars = [
        MarketData(timestamp=ts, symbol="NVDA", open=100.0, high=105.0, low=99.0, close=104.0, volume=1000.0),
        MarketData(timestamp=ts + timedelta(days=1), symbol="NVDA", open=104.0, high=108.0, low=103.0, close=107.0, volume=1500.0),
    ]

    valid, rejected = MarketValidator.validate_market_bars(bars)
    assert len(valid) == 2
    assert len(rejected) == 0


def test_reject_invalid_ohlc_invariants():
    ts = datetime.now(timezone.utc)
    invalid_bars = [
        # High lower than open
        MarketData(timestamp=ts, symbol="NVDA", open=100.0, high=95.0, low=90.0, close=92.0, volume=100.0),
        # Low higher than close
        MarketData(timestamp=ts + timedelta(days=1), symbol="NVDA", open=100.0, high=105.0, low=102.0, close=101.0, volume=100.0),
    ]

    valid, rejected = MarketValidator.validate_market_bars(invalid_bars)
    assert len(valid) == 0
    assert len(rejected) == 2
    assert "cannot be strictly less than" in rejected[0].reasons[0]


def test_reject_duplicate_market_timestamps():
    ts = datetime.now(timezone.utc)
    bars = [
        MarketData(timestamp=ts, symbol="NVDA", open=100.0, high=105.0, low=99.0, close=104.0, volume=1000.0),
        MarketData(timestamp=ts, symbol="NVDA", open=100.0, high=105.0, low=99.0, close=104.0, volume=1000.0),
    ]

    valid, rejected = MarketValidator.validate_market_bars(bars)
    assert len(valid) == 1
    assert len(rejected) == 1
    assert "duplicate timestamp" in rejected[0].reasons[0]


def test_reject_expired_options():
    now = datetime.now(timezone.utc)
    past_exp = now - timedelta(days=5)
    
    contracts = [
        OptionsData(
            timestamp=now,
            underlying_symbol="NVDA",
            expiration=past_exp,
            strike=100.0,
            option_type="CALL"
        )
    ]

    valid, rejected = MarketValidator.validate_options_contracts(contracts)
    assert len(valid) == 0
    assert len(rejected) == 1
    assert "must be >= snapshot timestamp" in rejected[0].reasons[0]
