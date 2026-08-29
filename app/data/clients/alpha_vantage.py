"""Alpha Vantage Market & Options Data Client with raw persistence and mock fallback."""

import json
import logging
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional
import httpx

from app.config import settings

logger = logging.getLogger(__name__)


class AlphaVantageClient:
    """Client for fetching stock prices and options data from Alpha Vantage."""

    BASE_URL = "https://www.alphavantage.co/query"

    def __init__(self, api_key: Optional[str] = None, raw_dir: Optional[Path] = None, use_mock: Optional[bool] = None):
        self.api_key = api_key or settings.ALPHA_VANTAGE_API_KEY
        self.raw_dir = raw_dir or settings.DATA_RAW_DIR
        self.use_mock = use_mock if use_mock is not None else (settings.USE_MOCK_DATA or not self.api_key)

        # Ensure raw directories exist
        (self.raw_dir / "stocks").mkdir(parents=True, exist_ok=True)
        (self.raw_dir / "options").mkdir(parents=True, exist_ok=True)

    def _save_raw_json(self, file_path: Path, payload: Dict[str, Any]) -> None:
        """Persist exact raw API payload without alteration."""
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
        logger.info("Saved raw JSON payload to %s", file_path)

    def get_daily_prices(self, symbol: str, outputsize: str = "full") -> Dict[str, Any]:
        """Fetch daily OHLCV prices for a stock symbol."""
        sym_clean = symbol.strip().upper()
        target_file = self.raw_dir / "stocks" / f"{sym_clean}.json"

        if self.use_mock or not self.api_key:
            logger.info("Using mock/synthetic generator for stock %s", sym_clean)
            payload = self._generate_mock_stock_data(sym_clean)
            self._save_raw_json(target_file, payload)
            return payload

        params = {
            "function": "TIME_SERIES_DAILY_ADJUSTED",
            "symbol": sym_clean,
            "outputsize": outputsize,
            "apikey": self.api_key,
        }

        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.get(self.BASE_URL, params=params)
                response.raise_for_status()
                payload = response.json()

            # Check if rate-limited or error note
            if "Note" in payload or "Error Message" in payload or "Information" in payload:
                msg = payload.get("Note") or payload.get("Error Message") or payload.get("Information")
                logger.warning("Alpha Vantage API limit/error for %s: %s. Falling back to mock data.", sym_clean, msg)
                payload = self._generate_mock_stock_data(sym_clean)

            self._save_raw_json(target_file, payload)
            return payload
        except Exception as e:
            logger.error("Failed to query Alpha Vantage daily for %s: %s. Using mock fallback.", sym_clean, str(e))
            payload = self._generate_mock_stock_data(sym_clean)
            self._save_raw_json(target_file, payload)
            return payload

    def get_options_chain(self, symbol: str) -> Dict[str, Any]:
        """Fetch options chain data for an underlying symbol."""
        sym_clean = symbol.strip().upper()
        target_file = self.raw_dir / "options" / f"{sym_clean}.json"

        if self.use_mock or not self.api_key:
            logger.info("Using mock/synthetic generator for options %s", sym_clean)
            payload = self._generate_mock_options_data(sym_clean)
            self._save_raw_json(target_file, payload)
            return payload

        params = {
            "function": "HISTORICAL_OPTIONS",
            "symbol": sym_clean,
            "apikey": self.api_key,
        }

        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.get(self.BASE_URL, params=params)
                response.raise_for_status()
                payload = response.json()

            if "Note" in payload or "Error Message" in payload or "Information" in payload:
                msg = payload.get("Note") or payload.get("Error Message") or payload.get("Information")
                logger.warning("Alpha Vantage options error for %s: %s. Falling back to mock data.", sym_clean, msg)
                payload = self._generate_mock_options_data(sym_clean)

            self._save_raw_json(target_file, payload)
            return payload
        except Exception as e:
            logger.error("Failed to query Alpha Vantage options for %s: %s. Using mock fallback.", sym_clean, str(e))
            payload = self._generate_mock_options_data(sym_clean)
            self._save_raw_json(target_file, payload)
            return payload

    def _generate_mock_stock_data(self, symbol: str, days: int = 300) -> Dict[str, Any]:
        """Generate realistic geometric Brownian motion price series for development and offline testing."""
        random.seed(abs(hash(symbol)) % 10000000)
        
        base_prices = {
            "NVDA": 125.0,
            "AAPL": 225.0,
            "MSFT": 420.0,
            "TSLA": 210.0,
            "SPY": 540.0,
            "QQQ": 470.0,
        }
        current_price = base_prices.get(symbol, 100.0)
        annual_drift = 0.12
        annual_vol = 0.28
        dt = 1.0 / 252.0

        end_date = datetime.now(timezone.utc).date()
        time_series: Dict[str, Dict[str, str]] = {}

        dates = []
        d = end_date - timedelta(days=int(days * 1.5))
        while len(dates) < days and d <= end_date:
            if d.weekday() < 5:  # Monday to Friday
                dates.append(d)
            d += timedelta(days=1)

        dates = dates[-days:]

        price = current_price * 0.75  # Start from lower in past
        for dt_val in dates:
            shock = random.gauss(0, 1)
            daily_return = (annual_drift - 0.5 * annual_vol**2) * dt + annual_vol * math.sqrt(dt) * shock
            open_p = price * (1 + random.uniform(-0.005, 0.005))
            close_p = price * math.exp(daily_return)
            high_p = max(open_p, close_p) * (1 + abs(random.gauss(0, 0.008)))
            low_p = min(open_p, close_p) * (1 - abs(random.gauss(0, 0.008)))
            vol = int(random.uniform(5_000_000, 35_000_000))

            date_str = dt_val.strftime("%Y-%m-%d")
            time_series[date_str] = {
                "1. open": f"{open_p:.4f}",
                "2. high": f"{high_p:.4f}",
                "3. low": f"{low_p:.4f}",
                "4. close": f"{close_p:.4f}",
                "5. adjusted close": f"{close_p:.4f}",
                "6. volume": str(vol),
                "7. dividend amount": "0.0000",
                "8. split coefficient": "1.0"
            }
            price = close_p

        return {
            "Meta Data": {
                "1. Information": "Daily Time Series with Splits and Dividend Events (Synthetic / Alpha Vantage compatible)",
                "2. Symbol": symbol,
                "3. Last Refreshed": end_date.strftime("%Y-%m-%d"),
                "4. Output Size": "Full size",
                "5. Time Zone": "UTC"
            },
            "Time Series (Daily)": time_series
        }

    def _generate_mock_options_data(self, symbol: str) -> Dict[str, Any]:
        """Generate realistic mock options chain data across multiple strikes and expiries."""
        random.seed((abs(hash(symbol)) + 42) % 10000000)
        base_prices = {
            "NVDA": 125.0,
            "AAPL": 225.0,
            "MSFT": 420.0,
            "TSLA": 210.0,
            "SPY": 540.0,
            "QQQ": 470.0,
        }
        spot = base_prices.get(symbol, 100.0)
        today = datetime.now(timezone.utc)
        today_str = today.strftime("%Y-%m-%d")

        expirations = [
            (today + timedelta(days=7)).strftime("%Y-%m-%d"),
            (today + timedelta(days=30)).strftime("%Y-%m-%d"),
            (today + timedelta(days=60)).strftime("%Y-%m-%d"),
        ]

        strike_multipliers = [0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15]
        contracts = []

        for exp in expirations:
            exp_date = datetime.strptime(exp, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            dte = max((exp_date - today).days, 1)
            t = dte / 365.0

            for m in strike_multipliers:
                strike = round(spot * m, 2)
                base_iv = random.uniform(0.22, 0.38)

                for opt_type in ["CALL", "PUT"]:
                    # Approximate Black-Scholes pricing
                    is_call = (opt_type == "CALL")
                    moneyness = spot / strike
                    intrinsic = max(0.0, (spot - strike) if is_call else (strike - spot))
                    time_value = spot * base_iv * math.sqrt(t) * 0.4
                    theo_price = round(intrinsic + time_value, 2)
                    spread = round(max(0.05, theo_price * 0.02), 2)
                    bid = round(max(0.01, theo_price - spread / 2), 2)
                    ask = round(theo_price + spread / 2, 2)
                    last = round(theo_price + random.uniform(-0.02, 0.02), 2)
                    vol = random.randint(100, 15000)
                    oi = random.randint(500, 50000)

                    # Greeks approximations
                    delta = round(0.5 + (0.3 if is_call else -0.3) * (moneyness - 1.0), 4)
                    delta = max(-1.0, min(1.0, delta))
                    gamma = round(0.02 / (spot * 0.01), 4)
                    theta = round(-0.05 * spot * base_iv / math.sqrt(dte), 4)
                    vega = round(0.01 * spot * math.sqrt(t), 4)

                    contracts.append({
                        "date": today_str,
                        "expiration": exp,
                        "strike": strike,
                        "type": opt_type,
                        "bid": bid,
                        "ask": ask,
                        "last": last,
                        "volume": vol,
                        "open_interest": oi,
                        "implied_volatility": round(base_iv, 4),
                        "delta": delta,
                        "gamma": gamma,
                        "theta": theta,
                        "vega": vega
                    })

        return {
            "symbol": symbol,
            "data": contracts
        }
