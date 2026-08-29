"""Options data normalizer for standard and provider-specific chains."""

import logging
from typing import Any, Dict, List, Union
from datetime import datetime, timezone
from app.data.models.options import OptionsData
from app.data.validators.market import MarketValidator

logger = logging.getLogger(__name__)


class OptionsNormalizer:
    """Normalizes raw input options chain payloads into canonical OptionsData instances."""

    @classmethod
    def normalize_alpha_vantage_options(cls, raw_json: Dict[str, Any], symbol: str) -> List[OptionsData]:
        """Normalize raw Alpha Vantage HISTORICAL_OPTIONS JSON response into canonical OptionsData list."""
        symbol_clean = symbol.strip().upper()
        data_list = raw_json.get("data") or raw_json.get("options") or []
        if isinstance(raw_json, list):
            data_list = raw_json

        records: List[OptionsData] = []
        for idx, item in enumerate(data_list):
            if not isinstance(item, dict):
                continue

            try:
                # Timestamps
                raw_ts = item.get("date") or item.get("timestamp") or datetime.now(timezone.utc).isoformat()
                if isinstance(raw_ts, str):
                    if len(raw_ts) == 10 and "-" in raw_ts:
                        ts_dt = datetime.strptime(raw_ts, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                    else:
                        ts_dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
                elif isinstance(raw_ts, datetime):
                    ts_dt = raw_ts
                else:
                    ts_dt = datetime.now(timezone.utc)

                if ts_dt.tzinfo is None:
                    ts_dt = ts_dt.replace(tzinfo=timezone.utc)

                raw_exp = item.get("expiration") or item.get("expiration_date") or raw_ts
                if isinstance(raw_exp, str):
                    if len(raw_exp) == 10 and "-" in raw_exp:
                        exp_dt = datetime.strptime(raw_exp, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                    else:
                        exp_dt = datetime.fromisoformat(raw_exp.replace("Z", "+00:00"))
                elif isinstance(raw_exp, datetime):
                    exp_dt = raw_exp
                else:
                    exp_dt = ts_dt

                if exp_dt.tzinfo is None:
                    exp_dt = exp_dt.replace(tzinfo=timezone.utc)

                raw_type = str(item.get("type") or item.get("option_type") or "CALL").strip().upper()
                opt_type = "CALL" if ("C" in raw_type or "CALL" in raw_type) else "PUT"

                def _clean_float(key_names: List[str]):
                    for k in key_names:
                        v = item.get(k)
                        if v is not None and str(v).strip() not in ("", "None", "null", "NaN", "nan"):
                            try:
                                return float(v)
                            except (ValueError, TypeError):
                                pass
                    return None

                record = OptionsData(
                    timestamp=ts_dt,
                    underlying_symbol=symbol_clean,
                    expiration=exp_dt,
                    strike=float(item.get("strike") or item.get("strike_price") or 0.0),
                    option_type=opt_type,
                    bid=_clean_float(["bid", "bid_price"]),
                    ask=_clean_float(["ask", "ask_price"]),
                    last_price=_clean_float(["last", "last_price", "mark"]),
                    volume=_clean_float(["volume", "vol"]),
                    open_interest=_clean_float(["open_interest", "oi"]),
                    implied_volatility=_clean_float(["implied_volatility", "iv"]),
                    delta=_clean_float(["delta"]),
                    gamma=_clean_float(["gamma"]),
                    theta=_clean_float(["theta"]),
                    vega=_clean_float(["vega"])
                )
                records.append(record)
            except Exception as e:
                logger.warning("Error normalizing options contract at index %d for %s: %s", idx, symbol_clean, str(e))

        valid_contracts, _ = MarketValidator.validate_options_contracts(records)
        return valid_contracts

    @classmethod
    def normalize_records(cls, raw_records: List[Union[Dict[str, Any], OptionsData]], default_symbol: str = "UNKNOWN") -> List[OptionsData]:
        """Normalize generic list of options contract dictionaries."""
        parsed: List[OptionsData] = []
        for idx, rec in enumerate(raw_records):
            if isinstance(rec, OptionsData):
                parsed.append(rec)
                continue

            if not isinstance(rec, dict):
                continue

            try:
                sym = rec.get("underlying_symbol") or rec.get("symbol") or default_symbol
                raw_ts = rec.get("timestamp") or rec.get("date") or datetime.now(timezone.utc).isoformat()
                if isinstance(raw_ts, str):
                    if len(raw_ts) == 10 and "-" in raw_ts:
                        ts_dt = datetime.strptime(raw_ts, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                    else:
                        ts_dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
                elif isinstance(raw_ts, datetime):
                    ts_dt = raw_ts
                else:
                    ts_dt = datetime.now(timezone.utc)

                if ts_dt.tzinfo is None:
                    ts_dt = ts_dt.replace(tzinfo=timezone.utc)

                raw_exp = rec.get("expiration") or rec.get("expiration_date") or raw_ts
                if isinstance(raw_exp, str):
                    if len(raw_exp) == 10 and "-" in raw_exp:
                        exp_dt = datetime.strptime(raw_exp, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                    else:
                        exp_dt = datetime.fromisoformat(raw_exp.replace("Z", "+00:00"))
                elif isinstance(raw_exp, datetime):
                    exp_dt = raw_exp
                else:
                    exp_dt = ts_dt

                if exp_dt.tzinfo is None:
                    exp_dt = exp_dt.replace(tzinfo=timezone.utc)

                raw_type = str(rec.get("option_type") or rec.get("type") or "CALL").strip().upper()
                opt_type = "CALL" if ("C" in raw_type or "CALL" in raw_type) else "PUT"

                def _parse_opt_float(v):
                    if v is not None and str(v).strip() not in ("", "None", "null", "NaN", "nan"):
                        try:
                            return float(v)
                        except (ValueError, TypeError):
                            return None
                    return None

                parsed.append(OptionsData(
                    timestamp=ts_dt,
                    underlying_symbol=str(sym).strip().upper(),
                    expiration=exp_dt,
                    strike=float(rec.get("strike", 0.0)),
                    option_type=opt_type,
                    bid=_parse_opt_float(rec.get("bid")),
                    ask=_parse_opt_float(rec.get("ask")),
                    last_price=_parse_opt_float(rec.get("last_price") or rec.get("last")),
                    volume=_parse_opt_float(rec.get("volume")),
                    open_interest=_parse_opt_float(rec.get("open_interest")),
                    implied_volatility=_parse_opt_float(rec.get("implied_volatility") or rec.get("iv")),
                    delta=_parse_opt_float(rec.get("delta")),
                    gamma=_parse_opt_float(rec.get("gamma")),
                    theta=_parse_opt_float(rec.get("theta")),
                    vega=_parse_opt_float(rec.get("vega"))
                ))
            except Exception as e:
                logger.warning("Error normalizing options record index %d: %s", idx, str(e))

        valid_contracts, _ = MarketValidator.validate_options_contracts(parsed)
        return valid_contracts
