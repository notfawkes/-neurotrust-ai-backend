"""Pydantic API Request Schemas for NeuroTrust AI."""

from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field
from app.data.models.market import MarketData
from app.data.models.options import OptionsData
from app.data.models.context import MarketContext


class AIAnalysisRequest(BaseModel):
    """Primary request payload for POST /ai/analyze."""
    symbol: str = Field(..., description="Stock ticker symbol (e.g. NVDA, AAPL)")
    timeframe: str = Field(default="1d", description="Timeframe bar interval (e.g. 1d)")
    market_data: List[Union[MarketData, Dict[str, Any]]] = Field(
        default_factory=list,
        description="Historical or recent OHLCV bars (if omitted, data pipeline auto-fetches or uses normalized store)"
    )
    options_data: List[Union[OptionsData, Dict[str, Any]]] = Field(
        default_factory=list,
        description="Current or historical options chain records"
    )
    market_context: Optional[Union[MarketContext, Dict[str, Any]]] = Field(
        default=None,
        description="Benchmark index / macro context (SPY, QQQ, VIX)"
    )


class PredictRequest(BaseModel):
    """Request payload for quick multi-agent prediction."""
    symbol: str = Field(..., description="Ticker symbol")
    market_data: List[Union[MarketData, Dict[str, Any]]] = Field(default_factory=list)


class RegimeRequest(BaseModel):
    """Request payload for market regime detection."""
    symbol: str = Field(..., description="Ticker symbol")
    market_data: List[Union[MarketData, Dict[str, Any]]] = Field(default_factory=list)


class DirectionRequest(BaseModel):
    """Request payload for directional forecasting."""
    symbol: str = Field(..., description="Ticker symbol")
    market_data: List[Union[MarketData, Dict[str, Any]]] = Field(default_factory=list)


class VolatilityRequest(BaseModel):
    """Request payload for volatility forecasting."""
    symbol: str = Field(..., description="Ticker symbol")
    market_data: List[Union[MarketData, Dict[str, Any]]] = Field(default_factory=list)


class ExplainRequest(BaseModel):
    """Request payload for explainability generation on precomputed intelligence."""
    symbol: str = Field(..., description="Ticker symbol")
    payload: Dict[str, Any] = Field(..., description="Structured agent and intelligence outputs to explain")


class BacktestRequest(BaseModel):
    """Request payload for running backtests."""
    symbol: str = Field(..., description="Ticker symbol")
    market_data: Optional[List[Dict[str, Any]]] = Field(default=None, description="Optional custom market bars")
    initial_capital: float = Field(default=100_000.0, ge=1_000.0, description="Initial portfolio cash")
    commission_pct: float = Field(default=0.0005, ge=0.0, description="Commission percentage per trade")
    slippage_pct: float = Field(default=0.0005, ge=0.0, description="Slippage percentage per trade")
