"""Trading Decision Agent synthesizing predictions into clear recommendations."""

import logging
from typing import Dict, Literal
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class DecisionOutput(BaseModel):
    """Trading decision outcome schema."""
    action: Literal["BUY", "SELL", "HOLD", "NO_TRADE"] = Field(..., description="Action recommendation")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in recommendation")
    risk: Literal["LOW", "MEDIUM", "HIGH"] = Field(..., description="Assessed risk profile")


class DecisionAgent:
    """Evaluates multi-agent intelligence to recommend trading actions without executing trades."""

    @staticmethod
    def evaluate(
        regime_label: str,
        regime_conf: float,
        direction_label: str,
        direction_prob: float,
        probabilities: Dict[str, float],
        expected_volatility: float,
        volatility_edge: float,
        calibrated_confidence: float
    ) -> DecisionOutput:
        """Formulate trade action and risk level."""
        regime_up = regime_label.upper()
        dir_up = direction_label.upper()
        p_up = probabilities.get("up", 0.0)
        p_down = probabilities.get("down", 0.0)

        # 1. Evaluate Risk
        if expected_volatility > 0.45 or regime_up == "HIGH_VOLATILITY":
            risk = "HIGH"
        elif expected_volatility > 0.25 or regime_up in ("SIDEWAYS", "BEARISH"):
            risk = "MEDIUM"
        else:
            risk = "LOW"

        # 2. Decision Logic
        if calibrated_confidence < 0.45:
            action = "NO_TRADE"
        elif regime_up == "HIGH_VOLATILITY" and calibrated_confidence < 0.65:
            action = "NO_TRADE"
        elif dir_up == "UP" and p_up >= 0.50 and regime_up in ("BULLISH", "LOW_VOLATILITY", "SIDEWAYS"):
            action = "BUY"
        elif dir_up == "DOWN" and p_down >= 0.50 and regime_up in ("BEARISH", "SIDEWAYS"):
            action = "SELL"
        elif dir_up == "NEUTRAL" or (p_up < 0.50 and p_down < 0.50):
            action = "HOLD"
        else:
            action = "HOLD"

        return DecisionOutput(
            action=action,
            confidence=round(calibrated_confidence, 4),
            risk=risk
        )
