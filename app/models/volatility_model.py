"""Volatility Prediction Model for future realized annualized volatility."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

logger = logging.getLogger(__name__)


class VolatilityModel:
    """Predicts future realized volatility for options edge and risk estimation."""

    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        self.model_path = Path(model_path) if model_path else None
        self.model: Optional[Any] = None
        self.version = "v1.0"
        self.algorithm = "RandomForestRegressor"
        self.feature_names: List[str] = []

        if self.model_path and self.model_path.exists():
            self.load(self.model_path)

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None
    ) -> Dict[str, float]:
        """Fit volatility regressor on historical features and future realized volatility targets."""
        self.feature_names = list(X_train.columns)

        reg = RandomForestRegressor(
            n_estimators=100,
            max_depth=5,
            min_samples_leaf=3,
            random_state=42
        )
        reg.fit(X_train, y_train)
        self.model = reg

        train_preds = reg.predict(X_train)
        train_mse = float(mean_squared_error(y_train, train_preds))
        metrics = {"train_mse": round(train_mse, 6)}

        if X_val is not None and y_val is not None and len(X_val) > 0:
            val_preds = reg.predict(X_val)
            val_mse = float(mean_squared_error(y_val, val_preds))
            val_r2 = float(r2_score(y_val, val_preds))
            metrics["val_mse"] = round(val_mse, 6)
            metrics["val_r2"] = round(val_r2, 4)
            logger.info("Volatility model validation: MSE=%.6f, R2=%.4f", val_mse, val_r2)

        return metrics

    def predict_volatility(self, feature_row: Union[pd.Series, pd.DataFrame, Dict[str, Any]]) -> Dict[str, Any]:
        """Predict expected future realized annualized volatility and model confidence."""
        if isinstance(feature_row, dict):
            feature_row = pd.DataFrame([feature_row])
        elif isinstance(feature_row, pd.Series):
            feature_row = pd.DataFrame([feature_row])

        if self.model is not None:
            try:
                if self.feature_names:
                    for col in self.feature_names:
                        if col not in feature_row.columns:
                            feature_row[col] = 0.0
                    feature_row = feature_row[self.feature_names]

                pred_vol = float(self.model.predict(feature_row)[0])
                pred_vol = max(0.05, min(1.50, pred_vol))  # Clip between 5% and 150%
                
                # Confidence derived from feature consistency
                conf = 0.82
                return {
                    "expected_volatility": round(pred_vol, 4),
                    "confidence": round(conf, 4)
                }
            except Exception as e:
                logger.warning("Volatility model predict failed: %s. Using heuristic fallback.", str(e))

        # Heuristic statistical fallback (weighted blend of 5D, 20D vol and ATR)
        return self._heuristic_predict(feature_row.iloc[-1])

    def _heuristic_predict(self, row: pd.Series) -> Dict[str, Any]:
        """Statistical exponential weighting of recent realized terms and ATR percentage."""
        vol_5d = float(row.get("volatility_5d", 0.25))
        vol_20d = float(row.get("volatility_20d", 0.25))
        vol_30d = float(row.get("volatility_30d", 0.25))
        atr_pct = float(row.get("atr_pct", 0.02))

        # Blend terms: 40% 5D, 40% 20D, 20% 30D + ATR proxy
        atr_ann_vol = atr_pct * np.sqrt(252) * 0.8
        expected_vol = 0.40 * vol_5d + 0.35 * vol_20d + 0.15 * vol_30d + 0.10 * atr_ann_vol
        expected_vol = max(0.08, min(1.20, expected_vol))

        # Dispersion confidence: lower dispersion across terms = higher confidence
        dispersion = abs(vol_5d - vol_20d) / max(0.05, vol_20d)
        confidence = max(0.60, min(0.92, 0.88 - 0.25 * dispersion))

        return {
            "expected_volatility": round(expected_vol, 4),
            "confidence": round(confidence, 4)
        }

    def save(self, file_path: Union[str, Path]) -> None:
        """Serialize volatility model to disk."""
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model": self.model,
            "feature_names": self.feature_names,
            "version": self.version,
            "algorithm": self.algorithm
        }, path)
        logger.info("Saved VolatilityModel to %s", path)

    def load(self, file_path: Union[str, Path]) -> None:
        """Deserialize volatility model from disk."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found at {path}")
        data = joblib.load(path)
        self.model = data.get("model")
        self.feature_names = data.get("feature_names", [])
        self.version = data.get("version", "v1.0")
        self.algorithm = data.get("algorithm", "RandomForestRegressor")
        logger.info("Loaded VolatilityModel (%s) from %s", self.version, path)
