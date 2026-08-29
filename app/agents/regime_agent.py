"""Regime Agent responsible for macroeconomic and structural market state detection."""

import logging
from typing import Any, Dict, Optional
import pandas as pd
from pydantic import BaseModel, Field

from app.models.regime_model import RegimeModel

logger = logging.getLogger(__name__)


class RegimeOutput(BaseModel):
    """Regime agent inference output."""
    label: str = Field(..., description="Detected market regime (BULLISH, BEARISH, SIDEWAYS, HIGH_VOLATILITY, LOW_VOLATILITY)")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Regime classification confidence")


class RegimeAgent:
    """Agent orchestrating market regime detection."""

    def __init__(self, model: Optional[RegimeModel] = None):
        self.model = model or RegimeModel()

    def analyze(self, features_row: pd.Series, context: Optional[Dict[str, Any]] = None) -> RegimeOutput:
        """Evaluate market regime using feature vectors and context."""
        pred = self.model.predict(features_row)
        return RegimeOutput(
            label=pred["regime"],
            confidence=pred["confidence"]
        )
