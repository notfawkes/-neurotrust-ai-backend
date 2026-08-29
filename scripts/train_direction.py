"""Script to train and serialize the Direction Prediction Model."""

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
from app.models.direction_model import DirectionModel
from app.models.model_registry import ModelRegistry, ModelMetadata

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_direction")


def main():
    parser = argparse.ArgumentParser(description="Train Direction Prediction Model.")
    parser.add_argument("--horizon", type=int, default=5, help="Prediction horizon in days")
    parser.add_argument("--up-threshold", type=float, default=0.02, help="Return threshold for UP label")
    parser.add_argument("--down-threshold", type=float, default=-0.02, help="Return threshold for DOWN label")
    args = parser.parse_args()

    pipeline = DataPipeline()
    symbols = settings.SUPPORTED_SYMBOLS

    train_feature_list = []
    train_label_list = []
    val_feature_list = []
    val_label_list = []

    logger.info("Gathering and preprocessing data for symbols: %s", ", ".join(symbols))

    for sym in symbols:
        try:
            m_df = pipeline.load_normalized_market(sym)
            if len(m_df) < 50:
                continue

            feats = FeatureBuilder.build_features(m_df)
            labels, _ = FeatureBuilder.generate_direction_labels(
                m_df,
                horizon_days=args.horizon,
                up_threshold=args.up_threshold,
                down_threshold=args.down_threshold
            )

            # Drop final horizon rows where future label is not yet resolved
            valid_idx = labels.index[:-args.horizon]
            feats_valid = feats.loc[valid_idx]
            labels_valid = labels.loc[valid_idx]

            # Chronological 80/20 split
            split_point = int(len(feats_valid) * 0.8)
            train_feature_list.append(feats_valid.iloc[:split_point])
            train_label_list.append(labels_valid.iloc[:split_point])
            val_feature_list.append(feats_valid.iloc[split_point:])
            val_label_list.append(labels_valid.iloc[split_point:])
        except Exception as e:
            logger.warning("Error processing %s for direction training: %s", sym, str(e))

    if not train_feature_list:
        logger.error("No training data available.")
        sys.exit(1)

    X_train = pd.concat(train_feature_list, axis=0).reset_index(drop=True)
    y_train = pd.concat(train_label_list, axis=0).reset_index(drop=True)
    X_val = pd.concat(val_feature_list, axis=0).reset_index(drop=True)
    y_val = pd.concat(val_label_list, axis=0).reset_index(drop=True)

    logger.info("Training samples: %d, Validation samples: %d", len(X_train), len(X_val))

    model = DirectionModel()
    metrics = model.fit(X_train, y_train, X_val, y_val)

    # Save artifact
    output_path = settings.MODELS_DIR / "direction" / "direction_model.joblib"
    model.save(output_path)

    # Register metadata
    registry = ModelRegistry()
    metadata = ModelMetadata(
        model_name="direction",
        model_type="Classifier",
        version=model.version,
        algorithm=model.algorithm,
        training_dataset=",".join(symbols),
        features=list(X_train.columns),
        metrics=metrics,
        file_path=str(output_path),
        status="ACTIVE"
    )
    registry.register_model(metadata)
    logger.info("Direction model training and registration finished successfully.")


if __name__ == "__main__":
    main()
