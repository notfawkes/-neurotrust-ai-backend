"""Script to normalize raw JSON data into validated Parquet files."""

import argparse
import json
import logging
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.config import settings
from app.data.pipeline import DataPipeline
from app.data.normalizers.market import MarketNormalizer
from app.data.normalizers.options import OptionsNormalizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("normalize_data")


def main():
    parser = argparse.ArgumentParser(description="Normalize raw market and options JSON into validated Parquet.")
    parser.add_argument("--symbol", type=str, default="NVDA", help="Ticker symbol to normalize")
    parser.add_argument("--all-universe", action="store_true", help="Normalize for entire supported symbol universe")
    args = parser.parse_args()

    pipeline = DataPipeline()
    symbols = settings.SUPPORTED_SYMBOLS if args.all_universe else [args.symbol.strip().upper()]

    for sym in symbols:
        logger.info("Normalizing and validating %s...", sym)
        raw_stock_file = settings.DATA_RAW_DIR / "stocks" / f"{sym}.json"
        raw_options_file = settings.DATA_RAW_DIR / "options" / f"{sym}.json"

        # Market normalization
        if raw_stock_file.exists():
            with open(raw_stock_file, "r", encoding="utf-8") as f:
                stock_json = json.load(f)
            bars = MarketNormalizer.normalize_alpha_vantage_daily(stock_json, sym)
            p_path = pipeline.save_normalized_market(sym, bars)
            logger.info("Normalized %d market bars -> %s", len(bars), p_path)
        else:
            bars, p_path = pipeline.ingest_and_process_market(sym)
            logger.info("Ingested and normalized %d market bars -> %s", len(bars), p_path)

        # Options normalization
        if raw_options_file.exists():
            with open(raw_options_file, "r", encoding="utf-8") as f:
                options_json = json.load(f)
            contracts = OptionsNormalizer.normalize_alpha_vantage_options(options_json, sym)
            opt_p_path = pipeline.save_normalized_options(sym, contracts)
            logger.info("Normalized %d options contracts -> %s", len(contracts), opt_p_path)
        else:
            contracts, opt_p_path = pipeline.ingest_and_process_options(sym)
            logger.info("Ingested and normalized %d options contracts -> %s", len(contracts), opt_p_path)

    logger.info("Normalization completed.")


if __name__ == "__main__":
    main()
