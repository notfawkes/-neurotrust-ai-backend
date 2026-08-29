"""Unit tests for Volatility Agent."""

import pytest
import pandas as pd
from app.agents.volatility_agent import VolatilityAgent


def test_volatility_agent_prediction():
    agent = VolatilityAgent()
    row = pd.Series({
        "volatility_5d": 0.28,
        "volatility_20d": 0.24,
        "volatility_30d": 0.22,
        "atr_pct": 0.022
    })

    out = agent.analyze(row)
    assert out.expected > 0.05
    assert 0.0 <= out.confidence <= 1.0
