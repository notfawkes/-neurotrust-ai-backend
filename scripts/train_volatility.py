"""Script to train and serialize the Volatility Prediction Model."""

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
from app.models.volatility_model import VolatilityModel
from app.models.model_registry import ModelRegistry, ModelMetadata

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_volatility")


def main():
    parser = argparse.ArgumentParser(description="Train Volatility Prediction Model.")
    parser.add_argument("--horizon", type=int, default=20, help="Future volatility realization horizon in days")
    args = parser.parse_args()

    pipeline = DataPipeline()
    symbols = settings.SUPPORTED_SYMBOLS

    train_feature_list = []
    train_label_list = []
    val_feature_list = []
    val_label_list = []

    logger.info("Gathering data for volatility training across symbols: %s", ", ".join(symbols))

    for sym in symbols:
        try:
            m_df = pipeline.load_normalized_market(sym)
            if len(m_df) < 60:
                continue

            feats = FeatureBuilder.build_features(m_df)
            labels = FeatureBuilder.generate_volatility_labels(m_df, horizon_days=args.horizon)

            # Drop ungrounded horizon rows at tail
            valid_mask = ~labels.isna()
            feats_valid = feats[valid_mask]
            labels_valid = labels[valid_mask]

            split_point = int(len(feats_valid) * 0.8)
            train_feature_list.append(feats_valid.iloc[:split_point])
            train_label_list.append(labels_valid.iloc[:split_point])
            val_feature_list.append(feats_valid.iloc[split_point:])
            val_label_list.append(labels_valid.iloc[split_point:])
        except Exception as e:
            logger.warning("Error processing %s for volatility training: %s", sym, str(e))

    if not train_feature_list:
        logger.error("No data available for volatility training.")
        sys.exit(1)

    X_train = pd.concat(train_feature_list, axis=0).reset_index(drop=True)
    y_train = pd.concat(train_label_list, axis=0).reset_index(drop=True)
    X_val = pd.concat(val_feature_list, axis=0).reset_index(drop=True)
    y_val = pd.concat(val_label_list, axis=0).reset_index(drop=True)

    model = VolatilityModel()
    metrics = model.fit(X_train, y_train, X_val, y_val)

    output_path = settings.MODELS_DIR / "volatility" / "volatility_model.joblib"
    model.save(output_path)

    registry = ModelRegistry()
    metadata = ModelMetadata(
        model_name="volatility",
        model_type="Regressor",
        version=model.version,
        algorithm=model.algorithm,
        training_dataset=",".join(symbols),
        features=list(X_train.columns),
        metrics=metrics,
        file_path=str(output_path),
        status="ACTIVE"
    )
    registry.register_model(metadata)
    logger.info("Volatility model training and registration finished.")


if __name__ == "__main__":
    main()
