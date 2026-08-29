"""Market & Options Data Validation Module."""

import logging
from typing import List, Tuple, Set, Dict, Any, Optional
from pydantic import BaseModel, Field
from app.data.models.market import MarketData
from app.data.models.options import OptionsData

logger = logging.getLogger(__name__)


class RejectedRecord(BaseModel):
    """Details of a record that failed validation."""
    record_index: int
    data: Dict[str, Any]
    reasons: List[str]


class ValidationResult(BaseModel):
    """Validation outcome report."""
    valid_market_data: List[MarketData] = Field(default_factory=list)
    valid_options_data: List[OptionsData] = Field(default_factory=list)
    rejected_market_records: List[RejectedRecord] = Field(default_factory=list)
    rejected_options_records: List[RejectedRecord] = Field(default_factory=list)
    total_received: int = 0
    total_valid: int = 0
    total_rejected: int = 0


class MarketValidator:
    """Rigorous validator ensuring market and options data integrity."""

    @staticmethod
    def validate_market_bars(bars: List[MarketData]) -> Tuple[List[MarketData], List[RejectedRecord]]:
        """Validate list of MarketData objects against financial time-series invariants."""
        valid_bars: List[MarketData] = []
        rejected: List[RejectedRecord] = []
        seen_keys: Set[Tuple[str, str]] = set()

        for idx, bar in enumerate(bars):
            reasons = []

            # 1. Check positive pricing & non-negative volume
            if bar.open <= 0:
                reasons.append(f"open price ({bar.open}) must be > 0")
            if bar.high <= 0:
                reasons.append(f"high price ({bar.high}) must be > 0")
            if bar.low <= 0:
                reasons.append(f"low price ({bar.low}) must be > 0")
            if bar.close <= 0:
                reasons.append(f"close price ({bar.close}) must be > 0")
            if bar.volume < 0:
                reasons.append(f"volume ({bar.volume}) must be >= 0")

            # 2. OHLC Invariants: high >= max(open, close, low) and low <= min(open, close, high)
            max_bound = max(bar.open, bar.close, bar.low)
            min_bound = min(bar.open, bar.close, bar.high)
            
            # Using small epsilon tolerance for float round-off
            eps = 1e-6
            if bar.high < (max_bound - eps):
                reasons.append(f"high ({bar.high}) cannot be strictly less than open ({bar.open}), close ({bar.close}), or low ({bar.low})")
            if bar.low > (min_bound + eps):
                reasons.append(f"low ({bar.low}) cannot be strictly greater than open ({bar.open}), close ({bar.close}), or high ({bar.high})")

            # 3. Deduplication (symbol + timestamp)
            ts_str = bar.timestamp.isoformat()
            key = (bar.symbol.upper(), ts_str)
            if key in seen_keys:
                reasons.append(f"duplicate timestamp ({ts_str}) for symbol {bar.symbol}")
            else:
                seen_keys.add(key)

            if reasons:
                logger.warning("Rejected MarketData record [%s:%s]: %s", bar.symbol, ts_str, "; ".join(reasons))
                rejected.append(RejectedRecord(
                    record_index=idx,
                    data=bar.model_dump(mode="json"),
                    reasons=reasons
                ))
            else:
                valid_bars.append(bar)

        # Sort valid bars chronologically
        valid_bars.sort(key=lambda b: b.timestamp)
        return valid_bars, rejected

    @staticmethod
    def validate_options_contracts(contracts: List[OptionsData]) -> Tuple[List[OptionsData], List[RejectedRecord]]:
        """Validate list of OptionsData objects against derivative contracts invariants."""
        valid_contracts: List[OptionsData] = []
        rejected: List[RejectedRecord] = []
        seen_keys: Set[Tuple[str, str, float, str, str]] = set()

        for idx, contract in enumerate(contracts):
            reasons = []

            # 1. Strike > 0
            if contract.strike <= 0:
                reasons.append(f"strike ({contract.strike}) must be > 0")

            # 2. Expiration >= Timestamp (must not expire in the past relative to snapshot)
            if contract.expiration < contract.timestamp:
                reasons.append(f"expiration ({contract.expiration.isoformat()}) must be >= snapshot timestamp ({contract.timestamp.isoformat()})")

            # 3. Option type
            if contract.option_type not in ("CALL", "PUT"):
                reasons.append(f"option_type ({contract.option_type}) must be CALL or PUT")

            # 4. Bid / Ask consistency if present
            if contract.bid is not None and contract.bid < 0:
                reasons.append(f"bid ({contract.bid}) cannot be negative")
            if contract.ask is not None and contract.ask < 0:
                reasons.append(f"ask ({contract.ask}) cannot be negative")
            if contract.bid is not None and contract.ask is not None and contract.bid > contract.ask:
                reasons.append(f"crossed market: bid ({contract.bid}) is greater than ask ({contract.ask})")

            # 5. Implied Volatility if present
            if contract.implied_volatility is not None and contract.implied_volatility < 0:
                reasons.append(f"implied volatility ({contract.implied_volatility}) cannot be negative")

            # 6. Deduplication (symbol + timestamp + strike + expiration + option_type)
            key = (
                contract.underlying_symbol.upper(),
                contract.timestamp.isoformat(),
                contract.strike,
                contract.expiration.isoformat(),
                contract.option_type
            )
            if key in seen_keys:
                reasons.append(f"duplicate option contract: {key}")
            else:
                seen_keys.add(key)

            if reasons:
                logger.warning("Rejected OptionsData record: %s", "; ".join(reasons))
                rejected.append(RejectedRecord(
                    record_index=idx,
                    data=contract.model_dump(mode="json"),
                    reasons=reasons
                ))
            else:
                valid_contracts.append(contract)

        return valid_contracts, rejected
