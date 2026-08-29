"""Market Regime Detection Model combining trend strength and volatility clustering."""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

logger = logging.getLogger(__name__)

REGIME_CLASSES = ["BULLISH", "BEARISH", "SIDEWAYS", "HIGH_VOLATILITY", "LOW_VOLATILITY"]


class RegimeModel:
    """Interpretable statistical and ML regime detection classifier."""

    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        self.model_path = Path(model_path) if model_path else None
        self.classifier: Optional[RandomForestClassifier] = None
        self.version = "v1.0"

        if self.model_path and self.model_path.exists():
            self.load(self.model_path)

    def fit(self, features_df: pd.DataFrame, market_df: pd.DataFrame) -> Dict[str, float]:
        """Train regime classifier based on pseudo-labels derived from trend and volatility bounds."""
        X = features_df.copy()
        y = self._generate_regime_labels(market_df, features_df)

        valid_mask = ~y.isna()
        X_train = X[valid_mask]
        y_train = y[valid_mask]

        if len(X_train) < 30:
            logger.warning("Small sample size for regime training (%d rows)", len(X_train))

        clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        clf.fit(X_train, y_train)
        self.classifier = clf

        acc = float(clf.score(X_train, y_train))
        logger.info("Regime model fit complete. Training Accuracy: %.4f", acc)
        return {"training_accuracy": round(acc, 4), "samples": len(X_train)}

    def predict(self, feature_row: Union[pd.Series, pd.DataFrame, Dict[str, Any]]) -> Dict[str, Any]:
        """Detect regime and compute confidence from feature vector."""
        if isinstance(feature_row, dict):
            feature_row = pd.DataFrame([feature_row])
        elif isinstance(feature_row, pd.Series):
            feature_row = pd.DataFrame([feature_row])

        if self.classifier is not None:
            try:
                probs = self.classifier.predict_proba(feature_row)[0]
                classes = self.classifier.classes_
                pred_idx = np.argmax(probs)
                regime = str(classes[pred_idx])
                confidence = float(probs[pred_idx])
                return {"regime": regime, "confidence": round(confidence, 4)}
            except Exception as e:
                logger.warning("ML regime prediction failed: %s. Using heuristic statistical fallback.", str(e))

        # Statistical heuristic fallback
        return self._heuristic_predict(feature_row.iloc[-1])

    def _heuristic_predict(self, row: pd.Series) -> Dict[str, Any]:
        """Deterministic rule-based regime classification based on moving averages and volatility."""
        rsi = float(row.get("rsi_14", 50.0))
        dist_sma_20 = float(row.get("dist_sma_20", 0.0))
        dist_sma_50 = float(row.get("dist_sma_50", 0.0))
        dist_sma_200 = float(row.get("dist_sma_200", 0.0))
        vol_20d = float(row.get("volatility_20d", 0.25))
        vix = float(row.get("vix_level", 18.0))

        # Check volatility regimes first
        if vix > 30.0 or vol_20d > 0.45:
            conf = min(0.95, 0.70 + (vix - 30.0) / 40.0)
            return {"regime": "HIGH_VOLATILITY", "confidence": round(conf, 4)}

        if vix < 13.0 and vol_20d < 0.14:
            conf = 0.85
            return {"regime": "LOW_VOLATILITY", "confidence": round(conf, 4)}

        # Trend regimes
        trend_score = 0.0
        if dist_sma_20 > 0: trend_score += 1.0
        if dist_sma_50 > 0: trend_score += 1.0
        if dist_sma_200 > 0: trend_score += 1.0
        if rsi > 55: trend_score += 1.0

        if trend_score >= 3.0:
            conf = 0.75 + 0.05 * (trend_score - 3.0) + (0.05 if rsi > 60 else 0.0)
            return {"regime": "BULLISH", "confidence": round(min(0.95, conf), 4)}
        elif trend_score <= 1.0:
            conf = 0.75 + 0.05 * (1.0 - trend_score) + (0.05 if rsi < 40 else 0.0)
            return {"regime": "BEARISH", "confidence": round(min(0.95, conf), 4)}
        else:
            return {"regime": "SIDEWAYS", "confidence": 0.82}

    def _generate_regime_labels(self, market_df: pd.DataFrame, features_df: pd.DataFrame) -> pd.Series:
        """Create regime labels from historical data for supervised training."""
        labels = pd.Series(index=market_df.index, dtype=str)
        for idx in market_df.index:
            row = features_df.loc[idx]
            pred = self._heuristic_predict(row)
            labels.loc[idx] = pred["regime"]
        return labels

    def save(self, file_path: Union[str, Path]) -> None:
        """Serialize model to disk via joblib."""
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"classifier": self.classifier, "version": self.version}, path)
        logger.info("Saved RegimeModel to %s", path)

    def load(self, file_path: Union[str, Path]) -> None:
        """Deserialize model from disk."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found at {path}")
        data = joblib.load(path)
        self.classifier = data.get("classifier")
        self.version = data.get("version", "v1.0")
        logger.info("Loaded RegimeModel (%s) from %s", self.version, path)
