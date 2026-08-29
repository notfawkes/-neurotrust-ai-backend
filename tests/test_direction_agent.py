"""Unit tests for Direction Agent."""

import pytest
import pandas as pd
from app.agents.direction_agent import DirectionAgent


def test_direction_agent_probabilities_sum_to_one():
    agent = DirectionAgent()
    features_row = pd.Series({
        "rsi_14": 62.0,
        "macd_hist": 0.85,
        "return_5d": 0.035,
        "dist_sma_20": 0.04
    })

    out = agent.analyze(features_row)
    assert out.prediction in ("UP", "DOWN", "NEUTRAL")
    assert 0.0 <= out.confidence <= 1.0
    
    probs = out.probabilities
    total_p = sum(probs.values())
    assert abs(total_p - 1.0) < 1e-3
    assert probs["up"] > probs["down"]
