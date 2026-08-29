"""Market data normalizer for standard and provider-specific feeds."""

import logging
from typing import Any, Dict, List, Union
from datetime import datetime, timezone
from app.data.models.market import MarketData
from app.data.validators.market import MarketValidator

logger = logging.getLogger(__name__)


class MarketNormalizer:
    """Normalizes raw input market payloads into canonical MarketData instances."""

    @classmethod
    def normalize_alpha_vantage_daily(cls, raw_json: Dict[str, Any], symbol: str) -> List[MarketData]:
        """Normalize raw Alpha Vantage Time Series (Daily) JSON response into canonical MarketData list."""
        symbol_clean = symbol.strip().upper()
        time_series = (
            raw_json.get("Time Series (Daily)") or
            raw_json.get("Time Series (Daily Adjusted)") or
            raw_json.get("Weekly Time Series") or
            raw_json.get("Monthly Time Series") or
            raw_json.get("data") or
            {}
        )

        records: List[MarketData] = []
        for date_str, bar_dict in time_series.items():
            if not isinstance(bar_dict, dict):
                continue

            try:
                # Support Alpha Vantage indexed keys ("1. open") as well as standard keys ("open")
                open_val = float(bar_dict.get("1. open") or bar_dict.get("open") or 0.0)
                high_val = float(bar_dict.get("2. high") or bar_dict.get("high") or 0.0)
                low_val = float(bar_dict.get("3. low") or bar_dict.get("low") or 0.0)
                close_val = float(bar_dict.get("4. close") or bar_dict.get("close") or 0.0)
                vol_val = float(bar_dict.get("5. volume") or bar_dict.get("6. volume") or bar_dict.get("volume") or 0.0)

                # Parse date string to UTC datetime
                if " " in date_str:
                    dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
                else:
                    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)

                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                else:
                    dt = dt.astimezone(timezone.utc)

                record = MarketData(
                    timestamp=dt,
                    symbol=symbol_clean,
                    open=open_val,
                    high=high_val,
                    low=low_val,
                    close=close_val,
                    volume=vol_val
                )
                records.append(record)
            except Exception as e:
                logger.warning("Error normalizing Alpha Vantage bar for %s on %s: %s", symbol_clean, date_str, str(e))

        # Run validation and deduplication
        valid_records, _ = MarketValidator.validate_market_bars(records)
        return valid_records

    @classmethod
    def normalize_records(cls, raw_records: List[Union[Dict[str, Any], MarketData]], default_symbol: str = "UNKNOWN") -> List[MarketData]:
        """Normalize generic list of dictionaries or existing MarketData instances."""
        parsed: List[MarketData] = []
        for idx, rec in enumerate(raw_records):
            if isinstance(rec, MarketData):
                parsed.append(rec)
                continue

            if not isinstance(rec, dict):
                logger.warning("Skipping non-dict record at index %d: %s", idx, type(rec))
                continue

            try:
                sym = rec.get("symbol") or rec.get("ticker") or default_symbol
                raw_ts = rec.get("timestamp") or rec.get("date") or rec.get("time")
                
                if isinstance(raw_ts, datetime):
                    dt = raw_ts
                elif isinstance(raw_ts, str):
                    if len(raw_ts) == 10 and "-" in raw_ts:
                        dt = datetime.strptime(raw_ts, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                    else:
                        dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
                else:
                    raise ValueError(f"Invalid timestamp value: {raw_ts}")

                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                else:
                    dt = dt.astimezone(timezone.utc)

                parsed.append(MarketData(
                    timestamp=dt,
                    symbol=str(sym).strip().upper(),
                    open=float(rec.get("open", 0.0)),
                    high=float(rec.get("high", 0.0)),
                    low=float(rec.get("low", 0.0)),
                    close=float(rec.get("close", 0.0)),
                    volume=float(rec.get("volume", 0.0))
                ))
            except Exception as e:
                logger.warning("Error normalizing generic record at index %d: %s", idx, str(e))

        valid_records, _ = MarketValidator.validate_market_bars(parsed)
        return valid_records
