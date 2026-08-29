"""Script to download raw stock and options data from Alpha Vantage."""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.config import settings
from app.data.clients.alpha_vantage import AlphaVantageClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("download_market_data")


def main():
    parser = argparse.ArgumentParser(description="Download raw stock and options market data.")
    parser.add_argument("--symbol", type=str, default="NVDA", help="Ticker symbol (e.g. NVDA, AAPL, MSFT)")
    parser.add_argument("--all-universe", action="store_true", help="Download for entire supported symbol universe")
    args = parser.parse_args()

    client = AlphaVantageClient()
    symbols = settings.SUPPORTED_SYMBOLS if args.all_universe else [args.symbol.strip().upper()]

    for sym in symbols:
        logger.info("Fetching raw stock prices for %s...", sym)
        stock_payload = client.get_daily_prices(sym)
        logger.info("Stock payload retrieved (%d top-level keys).", len(stock_payload))

        logger.info("Fetching raw options chain for %s...", sym)
        options_payload = client.get_options_chain(sym)
        logger.info("Options payload retrieved for %s.", sym)

    logger.info("Download completed successfully.")


if __name__ == "__main__":
    main()
