"""Integration tests for FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/ai/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["service"] == "neurotrust-ai"


def test_models_status_endpoint():
    resp = client.get("/ai/models/status")
    assert resp.status_code == 200
    data = resp.json()
    assert "status" in data
    assert "mock_mode" in data


def test_analyze_endpoint_with_mock_data():
    payload = {
        "symbol": "NVDA",
        "timeframe": "1d",
        "market_data": [],
        "options_data": []
    }
    resp = client.post("/ai/analyze", json=payload)
    assert resp.status_code == 200
    data = resp.json()

    # Verify canonical contract fields
    assert data["symbol"] == "NVDA"
    assert "regime" in data
    assert data["regime"]["label"] in ("BULLISH", "BEARISH", "SIDEWAYS", "HIGH_VOLATILITY", "LOW_VOLATILITY")
    assert "direction" in data
    assert data["direction"]["prediction"] in ("UP", "DOWN", "NEUTRAL")
    assert "probabilities" in data["direction"]
    assert "volatility" in data
    assert "options" in data
    assert "decision" in data
    assert data["decision"]["action"] in ("BUY", "SELL", "HOLD", "NO_TRADE")
    assert "explanation" in data
    assert "summary" in data["explanation"]
    assert "reasons" in data["explanation"]
    assert "signal" in data


def test_analyze_endpoint_with_custom_bars():
    market_bars = [
        {"timestamp": f"2026-08-{i:02d}T00:00:00Z", "open": 100.0 + i, "high": 105.0 + i, "low": 99.0 + i, "close": 104.0 + i, "volume": 1000000}
        for i in range(1, 20)
    ]
    payload = {
        "symbol": "AAPL",
        "timeframe": "1d",
        "market_data": market_bars,
        "options_data": []
    }
    resp = client.post("/ai/analyze", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["symbol"] == "AAPL"


def test_predict_endpoint():
    payload = {"symbol": "NVDA", "market_data": []}
    resp = client.post("/ai/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "regime" in data
    assert "direction" in data
    assert "decision" in data


def test_regime_endpoint():
    payload = {"symbol": "MSFT", "market_data": []}
    resp = client.post("/ai/regime", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "label" in data
    assert "confidence" in data


def test_direction_endpoint():
    payload = {"symbol": "TSLA", "market_data": []}
    resp = client.post("/ai/direction", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "prediction" in data
    assert "probabilities" in data


def test_volatility_endpoint():
    payload = {"symbol": "SPY", "market_data": []}
    resp = client.post("/ai/volatility", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "expected" in data
    assert "confidence" in data


def test_explain_endpoint():
    payload = {
        "symbol": "QQQ",
        "payload": {
            "symbol": "QQQ",
            "regime": {"label": "BULLISH", "confidence": 0.85},
            "direction": {"prediction": "UP", "confidence": 0.88, "probabilities": {"up": 0.88, "down": 0.05, "neutral": 0.07}},
            "volatility": {"expected": 0.22, "confidence": 0.80},
            "options": {"implied_volatility": 0.20, "volatility_edge": 0.02},
            "decision": {"action": "BUY", "confidence": 0.88, "risk": "LOW"}
        }
    }
    resp = client.post("/ai/explain", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "summary" in data
    assert isinstance(data["reasons"], list)


def test_backtest_endpoint():
    payload = {
        "symbol": "NVDA",
        "initial_capital": 50_000.0
    }
    resp = client.post("/ai/backtest", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["symbol"] == "NVDA"
    assert "metrics" in data
    assert "trades" in data
    assert "equity_curve" in data
