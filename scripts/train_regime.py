"""Script to train and serialize the Market Regime Detection Model."""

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
from app.models.regime_model import RegimeModel
from app.models.model_registry import ModelRegistry, ModelMetadata

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_regime")


def main():
    parser = argparse.ArgumentParser(description="Train Market Regime Detection Model.")
    args = parser.parse_args()

    pipeline = DataPipeline()
    symbols = settings.SUPPORTED_SYMBOLS

    all_features = []
    all_market = []

    logger.info("Gathering data for regime training across: %s", ", ".join(symbols))

    for sym in symbols:
        try:
            m_df = pipeline.load_normalized_market(sym)
            if len(m_df) < 50:
                continue
            feats = FeatureBuilder.build_features(m_df)
            all_features.append(feats)
            all_market.append(m_df)
        except Exception as e:
            logger.warning("Error loading %s for regime training: %s", sym, str(e))

    if not all_features:
        logger.error("No data available for regime training.")
        sys.exit(1)

    X = pd.concat(all_features, axis=0).reset_index(drop=True)
    m_combined = pd.concat(all_market, axis=0).reset_index(drop=True)

    model = RegimeModel()
    metrics = model.fit(X, m_combined)

    output_path = settings.MODELS_DIR / "regime" / "regime_model.joblib"
    model.save(output_path)

    registry = ModelRegistry()
    metadata = ModelMetadata(
        model_name="regime",
        model_type="Classifier",
        version=model.version,
        algorithm="RandomForestClassifier",
        training_dataset=",".join(symbols),
        features=list(X.columns),
        metrics=metrics,
        file_path=str(output_path),
        status="ACTIVE"
    )
    registry.register_model(metadata)
    logger.info("Regime model training and registration completed.")


if __name__ == "__main__":
    main()
