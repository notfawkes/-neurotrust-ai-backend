"""Unit tests for Regime Agent."""

import pytest
import pandas as pd
from app.agents.regime_agent import RegimeAgent


def test_regime_agent_bullish():
    agent = RegimeAgent()
    bullish_row = pd.Series({
        "rsi_14": 65.0,
        "dist_sma_20": 0.05,
        "dist_sma_50": 0.08,
        "dist_sma_200": 0.15,
        "volatility_20d": 0.20,
        "vix_level": 15.0
    })

    out = agent.analyze(bullish_row)
    assert out.label == "BULLISH"
    assert 0.5 <= out.confidence <= 1.0


def test_regime_agent_high_volatility():
    agent = RegimeAgent()
    panic_row = pd.Series({
        "rsi_14": 30.0,
        "dist_sma_20": -0.12,
        "dist_sma_50": -0.18,
        "dist_sma_200": -0.25,
        "volatility_20d": 0.55,
        "vix_level": 38.0
    })

    out = agent.analyze(panic_row)
    assert out.label == "HIGH_VOLATILITY"
    assert out.confidence >= 0.70
