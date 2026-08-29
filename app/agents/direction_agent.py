"""Direction Agent predicting probabilistic directional moves."""

import logging
from typing import Any, Dict, Optional
import pandas as pd
from pydantic import BaseModel, Field

from app.models.direction_model import DirectionModel

logger = logging.getLogger(__name__)


class DirectionOutput(BaseModel):
    """Direction agent output schema."""
    prediction: str = Field(..., description="UP, DOWN, or NEUTRAL")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence of primary direction")
    probabilities: Dict[str, float] = Field(..., description="Probabilities for up, down, and neutral")


class DirectionAgent:
    """Agent orchestrating direction forecasting."""

    def __init__(self, model: Optional[DirectionModel] = None):
        self.model = model or DirectionModel()

    def analyze(self, features_row: pd.Series, regime_label: Optional[str] = None) -> DirectionOutput:
        """Evaluate directional movement probability."""
        pred = self.model.predict_probabilities(features_row)
        return DirectionOutput(
            prediction=pred["prediction"],
            confidence=pred["confidence"],
            probabilities=pred["probabilities"]
        )
