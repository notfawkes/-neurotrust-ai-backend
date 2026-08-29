"""Market Context normalizer for index benchmarks and macro indicators."""

import logging
from typing import Any, Dict, List, Union
from datetime import datetime, timezone
from app.data.models.context import MarketContext

logger = logging.getLogger(__name__)


class ContextNormalizer:
    """Normalizes raw macro/index metrics into canonical MarketContext instances."""

    @classmethod
    def normalize_records(cls, raw_records: List[Union[Dict[str, Any], MarketContext]]) -> List[MarketContext]:
        """Normalize list of market context dictionaries."""
        parsed: List[MarketContext] = []
        for idx, rec in enumerate(raw_records):
            if isinstance(rec, MarketContext):
                parsed.append(rec)
                continue

            if not isinstance(rec, dict):
                continue

            try:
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

                def _clean_val(key):
                    v = rec.get(key)
                    if v is not None and str(v).strip() not in ("", "None", "null", "NaN", "nan"):
                        try:
                            return float(v)
                        except (ValueError, TypeError):
                            return None
                    return None

                parsed.append(MarketContext(
                    timestamp=ts_dt,
                    spy_return=_clean_val("spy_return"),
                    qqq_return=_clean_val("qqq_return"),
                    vix=_clean_val("vix")
                ))
            except Exception as e:
                logger.warning("Error normalizing context record index %d: %s", idx, str(e))

        parsed.sort(key=lambda c: c.timestamp)
        return parsed
