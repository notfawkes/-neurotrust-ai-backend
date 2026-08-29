"""Volatility Agent predicting realized future volatility."""

import logging
from typing import Optional
import pandas as pd
from pydantic import BaseModel, Field

from app.models.volatility_model import VolatilityModel

logger = logging.getLogger(__name__)


class VolatilityOutput(BaseModel):
    """Volatility agent output schema."""
    expected: float = Field(..., ge=0.0, description="Predicted annualized realized volatility")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in volatility projection")


class VolatilityAgent:
    """Agent predicting future realized market volatility."""

    def __init__(self, model: Optional[VolatilityModel] = None):
        self.model = model or VolatilityModel()

    def analyze(self, features_row: pd.Series) -> VolatilityOutput:
        """Run volatility forecasting."""
        pred = self.model.predict_volatility(features_row)
        return VolatilityOutput(
            expected=pred["expected_volatility"],
            confidence=pred["confidence"]
        )
