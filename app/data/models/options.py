"""Canonical Options Data Pydantic Model."""

from datetime import datetime, timezone
from typing import Optional, Literal
from pydantic import BaseModel, Field, field_validator


class OptionsData(BaseModel):
    """Canonical model representing single options contract snapshot."""
    timestamp: datetime = Field(..., description="UTC timestamp of the options snapshot")
    underlying_symbol: str = Field(..., description="Underlying ticker symbol (e.g. NVDA)")
    expiration: datetime = Field(..., description="UTC expiration date/time")
    strike: float = Field(..., gt=0, description="Strike price of option")
    option_type: Literal["CALL", "PUT"] = Field(..., description="CALL or PUT option")
    bid: Optional[float] = Field(default=None, ge=0, description="Current highest bid price")
    ask: Optional[float] = Field(default=None, ge=0, description="Current lowest ask price")
    last_price: Optional[float] = Field(default=None, ge=0, description="Last traded contract price")
    volume: Optional[float] = Field(default=None, ge=0, description="Contract trading volume")
    open_interest: Optional[float] = Field(default=None, ge=0, description="Total open interest")
    implied_volatility: Optional[float] = Field(default=None, ge=0, description="Annualized implied volatility (e.g. 0.35 = 35%)")
    delta: Optional[float] = Field(default=None, description="Option Delta")
    gamma: Optional[float] = Field(default=None, description="Option Gamma")
    theta: Optional[float] = Field(default=None, description="Option Theta")
    vega: Optional[float] = Field(default=None, description="Option Vega")

    @field_validator("timestamp", "expiration", mode="before")
    @classmethod
    def ensure_utc(cls, v):
        if isinstance(v, str):
            # Support YYYY-MM-DD format as well
            if len(v) == 10 and "-" in v:
                dt = datetime.strptime(v, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                return dt
            dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
        elif isinstance(v, datetime):
            dt = v
        else:
            raise ValueError(f"Invalid timestamp format: {v}")
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    @field_validator("underlying_symbol", mode="before")
    @classmethod
    def normalize_symbol(cls, v):
        if isinstance(v, str):
            return v.strip().upper()
        return v

    @field_validator("option_type", mode="before")
    @classmethod
    def normalize_option_type(cls, v):
        if isinstance(v, str):
            v_clean = v.strip().upper()
            if v_clean in ("C", "CALL", "CALLS"):
                return "CALL"
            elif v_clean in ("P", "PUT", "PUTS"):
                return "PUT"
        return v
