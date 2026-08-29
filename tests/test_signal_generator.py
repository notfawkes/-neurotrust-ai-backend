"""Unit tests for Canonical Signal Generator and Options Edge."""

import pytest
from app.intelligence.signal_generator import SignalGenerator, CanonicalSignal
from app.intelligence.options_edge import OptionsEdgeAnalyzer


def test_options_edge_calculation():
    edge_dict = OptionsEdgeAnalyzer.calculate_edge(
        expected_volatility=0.35,
        explicit_iv=0.24
    )
    assert edge_dict["expected_volatility"] == 0.35
    assert edge_dict["implied_volatility"] == 0.24
    assert abs(edge_dict["volatility_edge"] - 0.11) < 1e-4


def test_canonical_signal_generation():
    signal = SignalGenerator.generate_signal(
        symbol="NVDA",
        regime_label="BULLISH",
        regime_conf=0.86,
        direction_label="UP",
        direction_prob=0.87,
        probabilities={"up": 0.87, "down": 0.08, "neutral": 0.05},
        expected_volatility=0.35,
        implied_volatility=0.24,
        volatility_edge=0.11,
        confidence=0.87,
        decision_action="BUY",
        risk_level="LOW"
    )

    assert isinstance(signal, CanonicalSignal)
    assert signal.symbol == "NVDA"
    assert signal.action == "BUY"
    assert signal.confidence == 0.87
    assert signal.risk == "LOW"
    assert len(signal.reasons) > 0
