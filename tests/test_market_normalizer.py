"""Unit tests for Market Data Normalization."""

import pytest
from datetime import datetime, timezone
from app.data.normalizers.market import MarketNormalizer
from app.data.models.market import MarketData


def test_normalize_alpha_vantage_daily():
    raw_payload = {
        "Meta Data": {"2. Symbol": "NVDA"},
        "Time Series (Daily)": {
            "2026-08-28": {
                "1. open": "120.50",
                "2. high": "125.00",
                "3. low": "119.80",
                "4. close": "124.20",
                "5. volume": "15000000"
            },
            "2026-08-27": {
                "1. open": "118.00",
                "2. high": "121.00",
                "3. low": "117.50",
                "4. close": "120.00",
                "5. volume": "12000000"
            }
        }
    }

    bars = MarketNormalizer.normalize_alpha_vantage_daily(raw_payload, "NVDA")
    assert len(bars) == 2
    assert all(isinstance(b, MarketData) for b in bars)
    # Check chronological ordering
    assert bars[0].timestamp < bars[1].timestamp
    assert bars[1].close == 124.20
    assert bars[1].symbol == "NVDA"
    assert bars[1].timestamp.tzinfo == timezone.utc


def test_normalize_generic_records():
    raw_records = [
        {
            "symbol": "aapl ",
            "timestamp": "2026-08-28T00:00:00Z",
            "open": 220.0,
            "high": 225.0,
            "low": 219.0,
            "close": 224.0,
            "volume": 8000000
        },
        {
            "symbol": "AAPL",
            "date": "2026-08-27",
            "open": 218.0,
            "high": 221.0,
            "low": 217.0,
            "close": 219.5,
            "volume": 7500000
        }
    ]

    bars = MarketNormalizer.normalize_records(raw_records, default_symbol="AAPL")
    assert len(bars) == 2
    assert bars[0].symbol == "AAPL"
    assert bars[1].symbol == "AAPL"
    assert bars[0].timestamp.tzinfo == timezone.utc
    assert bars[0].timestamp < bars[1].timestamp


def test_normalize_empty_payload():
    bars = MarketNormalizer.normalize_alpha_vantage_daily({}, "NVDA")
    assert bars == []
    generic_bars = MarketNormalizer.normalize_records([])
    assert generic_bars == []
