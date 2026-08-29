"""Canonical Market Context Pydantic Model."""

from datetime import datetime, timezone
from typing import Optional
from pydantic import BaseModel, Field, field_validator


class MarketContext(BaseModel):
    """Canonical model for macro market benchmark context."""
    timestamp: datetime = Field(..., description="UTC timestamp of the context observation")
    spy_return: Optional[float] = Field(default=None, description="Daily or 1-period SPY benchmark return")
    qqq_return: Optional[float] = Field(default=None, description="Daily or 1-period QQQ benchmark return")
    vix: Optional[float] = Field(default=None, ge=0, description="CBOE Volatility Index (VIX) level")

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
