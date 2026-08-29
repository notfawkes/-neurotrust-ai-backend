"""Canonical Market Data Pydantic Model."""

from datetime import datetime, timezone
from pydantic import BaseModel, Field, field_validator


class MarketData(BaseModel):
    """Canonical model representing standard OHLCV stock/equity market bar."""
    timestamp: datetime = Field(..., description="UTC timestamp of the market bar")
    symbol: str = Field(..., description="Ticker symbol (e.g. NVDA, AAPL)")
    open: float = Field(..., gt=0, description="Opening price")
    high: float = Field(..., gt=0, description="Highest price during bar")
    low: float = Field(..., gt=0, description="Lowest price during bar")
    close: float = Field(..., gt=0, description="Closing price")
    volume: float = Field(..., ge=0, description="Trading volume during bar")

    @field_validator("timestamp", mode="before")
    @classmethod
    def ensure_utc(cls, v):
        if isinstance(v, str):
            dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
        elif isinstance(v, datetime):
            dt = v
        else:
            raise ValueError(f"Invalid timestamp format: {v}")
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    @field_validator("symbol", mode="before")
    @classmethod
    def normalize_symbol(cls, v):
        if isinstance(v, str):
            return v.strip().upper()
        return v
