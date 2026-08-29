"""Script to build and persist precomputed feature matrices."""

import argparse
import logging
import sys
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.config import settings
from app.data.pipeline import DataPipeline
from app.features.builder import FeatureBuilder

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("build_features")


def main():
    parser = argparse.ArgumentParser(description="Build feature matrix for stock symbols.")
    parser.add_argument("--symbol", type=str, default="NVDA", help="Ticker symbol")
    parser.add_argument("--all-universe", action="store_true", help="Build features for entire universe")
    args = parser.parse_args()

    pipeline = DataPipeline()
    symbols = settings.SUPPORTED_SYMBOLS if args.all_universe else [args.symbol.strip().upper()]

    settings.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    for sym in symbols:
        logger.info("Building features for %s...", sym)
        market_df = pipeline.load_normalized_market(sym)
        features_df = FeatureBuilder.build_features(market_df)
        
        # Merge timestamp and close for tracking
        merged_df = pd.concat([market_df[["timestamp", "close", "volume"]], features_df], axis=1)
        target_path = settings.DATA_PROCESSED_DIR / f"{sym}_features.parquet"
        merged_df.to_parquet(target_path, index=False)
        logger.info("Saved %d feature rows (%d columns) -> %s", len(merged_df), len(merged_df.columns), target_path)

    logger.info("Feature generation complete.")


if __name__ == "__main__":
    main()
