"""Multi-Factor Confidence Calibration Engine."""

import logging
from typing import Any, Dict, Literal
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class ConfidenceOutput(BaseModel):
    """Calibrated confidence response."""
    confidence: float = Field(..., ge=0.0, le=1.0, description="Overall calibrated confidence score")
    level: Literal["HIGH", "MEDIUM", "LOW"] = Field(..., description="Qualitative confidence tier")
    agreement_score: float = Field(..., ge=0.0, le=1.0, description="Inter-model agreement factor")


class ConfidenceEngine:
    """Combines direction probability, regime confidence, volatility confidence, and model alignment."""

    @staticmethod
    def calculate_confidence(
        direction_prob: float,
        regime_conf: float,
        volatility_conf: float,
        regime_label: str,
        direction_label: str
    ) -> ConfidenceOutput:
        """Synthesize multiple agent confidences and cross-model consistency into a single metric."""
        # 1. Agreement penalty or bonus between regime and direction
        # Bullish regime + UP direction => High agreement
        # Bearish regime + DOWN direction => High agreement
        # Sideways regime + NEUTRAL direction => High agreement
        # Conflicting signals (e.g. Bearish regime + UP direction) => Low agreement
        regime_upper = regime_label.upper()
        dir_upper = direction_label.upper()

        if (regime_upper == "BULLISH" and dir_upper == "UP") or \
           (regime_upper == "BEARISH" and dir_upper == "DOWN") or \
           (regime_upper == "SIDEWAYS" and dir_upper == "NEUTRAL") or \
           (regime_upper == "LOW_VOLATILITY" and dir_upper in ("NEUTRAL", "UP")):
            agreement = 1.0
        elif (regime_upper == "BULLISH" and dir_upper == "DOWN") or \
             (regime_upper == "BEARISH" and dir_upper == "UP"):
            agreement = 0.50  # Divergent signals
        else:
            agreement = 0.80

        # Weighted composition:
        # 45% direction probability, 25% regime confidence, 15% volatility confidence, 15% agreement
        raw_confidence = (
            0.45 * direction_prob +
            0.25 * regime_conf +
            0.15 * volatility_conf +
            0.15 * agreement
        )

        calibrated = round(max(0.10, min(0.98, raw_confidence)), 4)

        if calibrated >= 0.75:
            level = "HIGH"
        elif calibrated >= 0.50:
            level = "MEDIUM"
        else:
            level = "LOW"

        return ConfidenceOutput(
            confidence=calibrated,
            level=level,
            agreement_score=round(agreement, 4)
        )
