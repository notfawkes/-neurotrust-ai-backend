"""Pydantic API Response Schemas for NeuroTrust AI."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from app.intelligence.signal_generator import CanonicalSignal
from app.backtesting.metrics import PerformanceMetrics


class RegimeResponse(BaseModel):
    """Regime prediction component."""
    label: str = Field(..., description="BULLISH, BEARISH, SIDEWAYS, HIGH_VOLATILITY, or LOW_VOLATILITY")
    confidence: float = Field(..., description="Regime classification confidence")


class DirectionProbabilities(BaseModel):
    """Directional probability distribution."""
    up: float = Field(..., description="Probability of upward move")
    down: float = Field(..., description="Probability of downward move")
    neutral: float = Field(..., description="Probability of sideways/neutral move")


class DirectionResponse(BaseModel):
    """Direction prediction component."""
    prediction: str = Field(..., description="UP, DOWN, or NEUTRAL")
    confidence: float = Field(..., description="Confidence of primary prediction")
    probabilities: DirectionProbabilities = Field(..., description="Tri-class probability distribution")


class VolatilityResponse(BaseModel):
    """Volatility prediction component."""
    expected: float = Field(..., description="Expected annualized realized volatility")
    confidence: float = Field(..., description="Confidence in volatility projection")


class OptionsResponse(BaseModel):
    """Options volatility edge component."""
    implied_volatility: float = Field(..., description="Observed options implied volatility")
    volatility_edge: float = Field(..., description="Expected Volatility minus Implied Volatility")


class DecisionResponse(BaseModel):
    """Trading decision component."""
    action: str = Field(..., description="BUY, SELL, HOLD, or NO_TRADE")
    confidence: float = Field(..., description="Decision confidence")
    risk: str = Field(..., description="LOW, MEDIUM, or HIGH")


class ExplanationResponse(BaseModel):
    """Structured explanation component."""
    summary: str = Field(..., description="Executive narrative summary")
    reasons: List[str] = Field(default_factory=list, description="Specific analytical justification bullets")


class SignalResponse(BaseModel):
    """Signal response envelope."""
    signal: CanonicalSignal


class AIAnalysisResponse(BaseModel):
    """Primary response contract for POST /ai/analyze."""
    symbol: str = Field(..., description="Target ticker symbol")
    regime: RegimeResponse = Field(..., description="Market regime intelligence")
    direction: DirectionResponse = Field(..., description="Directional forecast intelligence")
    volatility: VolatilityResponse = Field(..., description="Volatility forecast intelligence")
    options: OptionsResponse = Field(..., description="Options volatility edge intelligence")
    decision: DecisionResponse = Field(..., description="Synthesized action decision")
    explanation: ExplanationResponse = Field(..., description="LLM/rule explainable reasoning")
    signal: Optional[CanonicalSignal] = Field(default=None, description="Canonical flat signal representation")


class PredictResponse(BaseModel):
    """Consolidated quick prediction response."""
    symbol: str
    regime: RegimeResponse
    direction: DirectionResponse
    volatility: VolatilityResponse
    decision: DecisionResponse


class BacktestResponse(BaseModel):
    """Backtest simulation results response."""
    symbol: str
    start_date: str
    end_date: str
    initial_capital: float
    final_capital: float
    metrics: PerformanceMetrics
    trades: List[Dict[str, Any]]
    equity_curve: List[Dict[str, Any]]


class ModelStatusResponse(BaseModel):
    """Model registry status response."""
    status: str = "ONLINE"
    mock_mode: bool
    total_models: int
    models: Dict[str, Any]


class HealthResponse(BaseModel):
    """Service health check response."""
    status: str = "ok"
    service: str = "neurotrust-ai"
    version: str = "1.0.0"
    mock_mode: bool
