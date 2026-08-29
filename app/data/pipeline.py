"""Data pipeline coordinator for raw ingestion, normalization, validation, and Parquet persistence."""

import logging
from pathlib import Path
from typing import List, Optional, Tuple
import pandas as pd

from app.config import settings
from app.data.clients.alpha_vantage import AlphaVantageClient
from app.data.models.market import MarketData
from app.data.models.options import OptionsData
from app.data.normalizers.market import MarketNormalizer
from app.data.normalizers.options import OptionsNormalizer

logger = logging.getLogger(__name__)


class DataPipeline:
    """End-to-end data pipeline orchestrator for NeuroTrust AI."""

    def __init__(self, client: Optional[AlphaVantageClient] = None):
        self.client = client or AlphaVantageClient()
        self.market_parquet_dir = settings.DATA_NORMALIZED_DIR / "market"
        self.options_parquet_dir = settings.DATA_NORMALIZED_DIR / "options"

        self.market_parquet_dir.mkdir(parents=True, exist_ok=True)
        self.options_parquet_dir.mkdir(parents=True, exist_ok=True)

    def ingest_and_process_market(self, symbol: str) -> Tuple[List[MarketData], Path]:
        """Fetch raw daily stock data, normalize, validate, and persist to Parquet."""
        sym = symbol.strip().upper()
        raw_json = self.client.get_daily_prices(sym)
        bars = MarketNormalizer.normalize_alpha_vantage_daily(raw_json, sym)
        if not bars:
            raise ValueError(f"No valid market bars could be normalized for symbol {sym}")
        parquet_path = self.save_normalized_market(sym, bars)
        return bars, parquet_path

    def ingest_and_process_options(self, symbol: str) -> Tuple[List[OptionsData], Path]:
        """Fetch raw options data, normalize, validate, and persist to Parquet."""
        sym = symbol.strip().upper()
        raw_json = self.client.get_options_chain(sym)
        contracts = OptionsNormalizer.normalize_alpha_vantage_options(raw_json, sym)
        parquet_path = self.save_normalized_options(sym, contracts)
        return contracts, parquet_path

    def save_normalized_market(self, symbol: str, bars: List[MarketData]) -> Path:
        """Save normalized MarketData records to Parquet file."""
        sym = symbol.strip().upper()
        df = pd.DataFrame([b.model_dump() for b in bars])
        if not df.empty and "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.sort_values("timestamp").reset_index(drop=True)
        
        target_path = self.market_parquet_dir / f"{sym}.parquet"
        df.to_parquet(target_path, index=False)
        logger.info("Saved %d normalized market rows to %s", len(df), target_path)
        return target_path

    def save_normalized_options(self, symbol: str, contracts: List[OptionsData]) -> Path:
        """Save normalized OptionsData records to Parquet file."""
        sym = symbol.strip().upper()
        if contracts:
            df = pd.DataFrame([c.model_dump() for c in contracts])
            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            if "expiration" in df.columns:
                df["expiration"] = pd.to_datetime(df["expiration"], utc=True)
            df = df.sort_values(["timestamp", "expiration", "strike"]).reset_index(drop=True)
        else:
            df = pd.DataFrame(columns=[
                "timestamp", "underlying_symbol", "expiration", "strike", "option_type",
                "bid", "ask", "last_price", "volume", "open_interest", "implied_volatility",
                "delta", "gamma", "theta", "vega"
            ])
        target_path = self.options_parquet_dir / f"{sym}.parquet"
        df.to_parquet(target_path, index=False)
        logger.info("Saved %d normalized options contracts to %s", len(df), target_path)
        return target_path

    def load_normalized_market(self, symbol: str) -> pd.DataFrame:
        """Load normalized market data from Parquet; if not found, fetch & create it."""
        sym = symbol.strip().upper()
        path = self.market_parquet_dir / f"{sym}.parquet"
        if not path.exists():
            _, path = self.ingest_and_process_market(sym)
        df = pd.read_parquet(path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df.sort_values("timestamp").reset_index(drop=True)

    def load_normalized_options(self, symbol: str) -> pd.DataFrame:
        """Load normalized options data from Parquet; if not found, fetch & create it."""
        sym = symbol.strip().upper()
        path = self.options_parquet_dir / f"{sym}.parquet"
        if not path.exists():
            _, path = self.ingest_and_process_options(sym)
        df = pd.read_parquet(path)
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df["expiration"] = pd.to_datetime(df["expiration"], utc=True)
        return df
