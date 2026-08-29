"""Unit tests for Confidence Engine."""

import pytest
from app.intelligence.confidence import ConfidenceEngine


def test_confidence_high_agreement():
    # Bullish regime + UP direction => High confidence
    out = ConfidenceEngine.calculate_confidence(
        direction_prob=0.85,
        regime_conf=0.88,
        volatility_conf=0.80,
        regime_label="BULLISH",
        direction_label="UP"
    )

    assert out.confidence >= 0.75
    assert out.level == "HIGH"
    assert out.agreement_score == 1.0


def test_confidence_conflicting_signals():
    # Bullish regime + DOWN direction => Penalized confidence
    out = ConfidenceEngine.calculate_confidence(
        direction_prob=0.55,
        regime_conf=0.70,
        volatility_conf=0.70,
        regime_label="BULLISH",
        direction_label="DOWN"
    )

    assert out.agreement_score == 0.50
    assert out.confidence < 0.75
