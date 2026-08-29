"""Unit tests for Options Data Normalization."""

import pytest
from datetime import datetime, timezone
from app.data.normalizers.options import OptionsNormalizer
from app.data.models.options import OptionsData


def test_normalize_alpha_vantage_options():
    raw_payload = {
        "symbol": "NVDA",
        "data": [
            {
                "date": "2026-08-28",
                "expiration": "2026-09-18",
                "strike": "125.0",
                "type": "CALL",
                "bid": "4.50",
                "ask": "4.70",
                "last": "4.60",
                "volume": "1200",
                "open_interest": "5000",
                "implied_volatility": "0.32",
                "delta": "0.52"
            },
            {
                "date": "2026-08-28",
                "expiration": "2026-09-18",
                "strike": "125.0",
                "type": "P",
                "bid": "3.80",
                "ask": "4.00",
                "last": "3.90",
                "volume": "800",
                "open_interest": "4200",
                "implied_volatility": "0.34",
                "delta": "-0.48"
            }
        ]
    }

    contracts = OptionsNormalizer.normalize_alpha_vantage_options(raw_payload, "NVDA")
    assert len(contracts) == 2
    assert all(isinstance(c, OptionsData) for c in contracts)
    assert contracts[0].option_type == "CALL"
    assert contracts[1].option_type == "PUT"
    assert contracts[0].underlying_symbol == "NVDA"
    assert contracts[0].implied_volatility == 0.32
    assert contracts[0].delta == 0.52


def test_normalize_options_empty_values():
    raw_records = [
        {
            "underlying_symbol": "MSFT",
            "timestamp": "2026-08-28T16:00:00Z",
            "expiration": "2026-10-16T16:00:00Z",
            "strike": 420.0,
            "option_type": "CALL",
            "bid": "None",
            "ask": "",
            "last_price": None,
            "volume": 0,
            "open_interest": None,
            "implied_volatility": "NaN"
        }
    ]

    contracts = OptionsNormalizer.normalize_records(raw_records, default_symbol="MSFT")
    assert len(contracts) == 1
    assert contracts[0].bid is None
    assert contracts[0].ask is None
    assert contracts[0].last_price is None
    assert contracts[0].volume == 0.0
    assert contracts[0].implied_volatility is None
