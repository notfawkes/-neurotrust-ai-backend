"""Canonical Trading Intelligence Signal Generator."""

import logging
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class CanonicalSignal(BaseModel):
    """Primary AI -> Backend contract schema for trading intelligence signals."""
    symbol: str = Field(..., description="Target ticker symbol")
    action: Literal["BUY", "SELL", "HOLD", "NO_TRADE"] = Field(..., description="Actionable decision signal")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Calibrated decision confidence (0 to 1)")
    expected_return: float = Field(..., description="Estimated directional return over horizon")
    expected_volatility: float = Field(..., ge=0.0, description="Predicted annualized realized volatility")
    implied_volatility: float = Field(..., ge=0.0, description="Observed options implied volatility")
    volatility_edge: float = Field(..., description="expected_volatility - implied_volatility")
    regime: str = Field(..., description="Detected market regime (BULLISH, BEARISH, etc.)")
    risk: Literal["LOW", "MEDIUM", "HIGH"] = Field(..., description="Calculated risk tier")
    reasons: List[str] = Field(default_factory=list, description="Core analytical justifications")


class SignalGenerator:
    """Synthesizes agent outputs into canonical trading intelligence signals."""

    @classmethod
    def generate_signal(
        cls,
        symbol: str,
        regime_label: str,
        regime_conf: float,
        direction_label: str,
        direction_prob: float,
        probabilities: Dict[str, float],
        expected_volatility: float,
        implied_volatility: float,
        volatility_edge: float,
        confidence: float,
        decision_action: str,
        risk_level: str,
        reasons: Optional[List[str]] = None
    ) -> CanonicalSignal:
        """Create canonical intelligence signal."""
        sym_clean = symbol.strip().upper()
        
        # Estimate expected return proportional to direction probability and volatility
        p_up = probabilities.get("up", 0.33)
        p_down = probabilities.get("down", 0.33)
        net_bias = p_up - p_down
        
        # Rough 5-day return expectation: net_bias * (expected_volatility / sqrt(252)) * sqrt(5)
        period_vol = (expected_volatility / 15.87) * 2.236
        expected_ret = round(float(net_bias * period_vol * 1.5), 4)

        if not reasons:
            reasons = []
            reasons.append(f"Market regime detected as {regime_label} ({regime_conf*100:.1f}% confidence)")
            reasons.append(f"Direction model projects {direction_label} ({direction_prob*100:.1f}% probability)")
            if abs(volatility_edge) > 0.03:
                edge_desc = "exceeds" if volatility_edge > 0 else "trades below"
                reasons.append(f"Expected volatility ({expected_volatility*100:.1f}%) {edge_desc} implied volatility ({implied_volatility*100:.1f}%) by {abs(volatility_edge)*100:.1f}%")

        # Map decision action
        action_map = {
            "BUY": "BUY",
            "SELL": "SELL",
            "HOLD": "HOLD",
            "NO_TRADE": "NO_TRADE"
        }
        action_clean = action_map.get(decision_action.upper(), "NO_TRADE")

        # Map risk
        risk_clean = risk_level.upper() if risk_level.upper() in ("LOW", "MEDIUM", "HIGH") else "MEDIUM"

        return CanonicalSignal(
            symbol=sym_clean,
            action=action_clean,
            confidence=round(confidence, 4),
            expected_return=expected_ret,
            expected_volatility=round(expected_volatility, 4),
            implied_volatility=round(implied_volatility, 4),
            volatility_edge=round(volatility_edge, 4),
            regime=regime_label,
            risk=risk_clean,
            reasons=reasons
        )
