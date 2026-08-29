"""Market Direction Prediction Model (UP, DOWN, NEUTRAL) with calibrated probabilities."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

logger = logging.getLogger(__name__)

DIRECTION_CLASSES = ["UP", "DOWN", "NEUTRAL"]


class DirectionModel:
    """Directional classification model producing probabilistic outputs for market moves."""

    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        self.model_path = Path(model_path) if model_path else None
        self.model: Optional[Any] = None
        self.classes: List[str] = DIRECTION_CLASSES
        self.version = "v1.0"
        self.algorithm = "GradientBoostingClassifier"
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
        """Fit direction model chronologically without time-series shuffling."""
        unique_classes = list(np.unique(y_train))
        if len(unique_classes) < 2:
            raise ValueError(f"DirectionModel requires at least 2 distinct target classes to fit. Got: {unique_classes}")

        self.feature_names = list(X_train.columns)
        
        # We use GradientBoostingClassifier or RandomForestClassifier
        clf = GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.85,
            random_state=42
        )
        clf.fit(X_train, y_train)
        self.model = clf
        self.classes = list(clf.classes_)

        train_preds = clf.predict(X_train)
        train_acc = float(accuracy_score(y_train, train_preds))
        metrics = {"train_accuracy": round(train_acc, 4)}

        if X_val is not None and y_val is not None and len(X_val) > 0:
            val_preds = clf.predict(X_val)
            val_acc = float(accuracy_score(y_val, val_preds))
            val_f1 = float(f1_score(y_val, val_preds, average="weighted", zero_division=0))
            metrics["val_accuracy"] = round(val_acc, 4)
            metrics["val_f1"] = round(val_f1, 4)
            logger.info("Direction model validation metrics: Acc=%.4f, F1=%.4f", val_acc, val_f1)

        return metrics

    def predict_probabilities(self, feature_row: Union[pd.Series, pd.DataFrame, Dict[str, Any]]) -> Dict[str, Any]:
        """Predict class probabilities and primary direction."""
        if isinstance(feature_row, dict):
            feature_row = pd.DataFrame([feature_row])
        elif isinstance(feature_row, pd.Series):
            feature_row = pd.DataFrame([feature_row])

        if self.model is not None:
            try:
                # Align columns if feature_names are saved
                if self.feature_names:
                    for col in self.feature_names:
                        if col not in feature_row.columns:
                            feature_row[col] = 0.0
                    feature_row = feature_row[self.feature_names]

                probs = self.model.predict_proba(feature_row)[0]
                classes = [str(c).upper() for c in self.model.classes_]
                prob_map = dict(zip(classes, probs))

                p_up = float(prob_map.get("UP", 0.0))
                p_down = float(prob_map.get("DOWN", 0.0))
                p_neutral = float(prob_map.get("NEUTRAL", 0.0))

                # Normalize to ensure sum is 1.0
                total = p_up + p_down + p_neutral
                if total > 0:
                    p_up, p_down, p_neutral = p_up / total, p_down / total, p_neutral / total

                # Primary prediction
                scores = {"UP": p_up, "DOWN": p_down, "NEUTRAL": p_neutral}
                pred_direction = max(scores, key=scores.get)

                return {
                    "prediction": pred_direction,
                    "confidence": round(scores[pred_direction], 4),
                    "probabilities": {
                        "up": round(p_up, 4),
                        "down": round(p_down, 4),
                        "neutral": round(p_neutral, 4)
                    }
                }
            except Exception as e:
                logger.warning("Direction model predict_proba failed: %s. Using heuristic fallback.", str(e))

        # Statistical heuristic baseline
        return self._heuristic_predict(feature_row.iloc[-1])

    def _heuristic_predict(self, row: pd.Series) -> Dict[str, Any]:
        """Deterministic heuristic direction estimation from technical momentum signals."""
        rsi = float(row.get("rsi_14", 50.0))
        macd_hist = float(row.get("macd_hist", 0.0))
        ret_5d = float(row.get("return_5d", 0.0))
        dist_sma_20 = float(row.get("dist_sma_20", 0.0))

        score = 0.0
        # Momentum score (-3 to +3)
        if rsi > 55: score += 1.0
        elif rsi < 45: score -= 1.0

        if macd_hist > 0: score += 1.0
        elif macd_hist < 0: score -= 1.0

        if ret_5d > 0.01: score += 1.0
        elif ret_5d < -0.01: score -= 1.0

        if score >= 2.0:
            up_p = min(0.85, 0.55 + 0.10 * score)
            down_p = (1.0 - up_p) * 0.3
            neu_p = 1.0 - up_p - down_p
            pred = "UP"
        elif score <= -2.0:
            down_p = min(0.85, 0.55 + 0.10 * abs(score))
            up_p = (1.0 - down_p) * 0.3
            neu_p = 1.0 - up_p - down_p
            pred = "DOWN"
        else:
            neu_p = 0.60
            up_p = 0.20 + (0.05 if dist_sma_20 > 0 else -0.05)
            down_p = 1.0 - neu_p - up_p
            pred = "NEUTRAL"

        return {
            "prediction": pred,
            "confidence": round(max(up_p, down_p, neu_p), 4),
            "probabilities": {
                "up": round(up_p, 4),
                "down": round(down_p, 4),
                "neutral": round(neu_p, 4)
            }
        }

    def save(self, file_path: Union[str, Path]) -> None:
        """Serialize direction model and feature names to disk."""
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model": self.model,
            "classes": self.classes,
            "feature_names": self.feature_names,
            "version": self.version,
            "algorithm": self.algorithm
        }, path)
        logger.info("Saved DirectionModel to %s", path)

    def load(self, file_path: Union[str, Path]) -> None:
        """Deserialize direction model from disk."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found at {path}")
        data = joblib.load(path)
        self.model = data.get("model")
        self.classes = data.get("classes", DIRECTION_CLASSES)
        self.feature_names = data.get("feature_names", [])
        self.version = data.get("version", "v1.0")
        self.algorithm = data.get("algorithm", "GradientBoostingClassifier")
        logger.info("Loaded DirectionModel (%s) from %s", self.version, path)
