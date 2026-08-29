"""Model Registry for cataloging and tracking model versions, artifacts, and evaluation metrics."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from app.config import settings

logger = logging.getLogger(__name__)


class ModelMetadata(BaseModel):
    """Metadata descriptor for a trained ML model."""
    model_name: str = Field(..., description="Logical model identifier (direction, regime, volatility)")
    model_type: str = Field(..., description="Classifier or Regressor")
    version: str = Field(default="v1.0", description="Semantic version string")
    algorithm: str = Field(..., description="Underlying ML algorithm (e.g. XGBoost, RandomForest)")
    trained_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(), description="ISO timestamp")
    training_dataset: str = Field(default="NVDA,AAPL,MSFT,TSLA,SPY,QQQ", description="Datasets used for training")
    features: List[str] = Field(default_factory=list, description="Input feature names")
    metrics: Dict[str, Any] = Field(default_factory=dict, description="Evaluation metrics (accuracy, F1, MSE, etc.)")
    file_path: str = Field(..., description="Path to serialized joblib model")
    status: str = Field(default="ACTIVE", description="ACTIVE, DEPRECATED, or EXPERIMENTAL")


class ModelRegistry:
    """Central registry manager for model artifacts."""

    def __init__(self, registry_file: Optional[Path] = None):
        self.registry_file = registry_file or (settings.MODELS_DIR / "registry.json")
        self.registry_file.parent.mkdir(parents=True, exist_ok=True)

    def register_model(self, metadata: ModelMetadata) -> None:
        """Register a new or updated model in the registry."""
        registry = self.list_models()
        registry[metadata.model_name] = metadata.model_dump()

        with open(self.registry_file, "w", encoding="utf-8") as f:
            json.dump(registry, f, indent=2)
        logger.info("Registered model '%s' (v%s) to %s", metadata.model_name, metadata.version, self.registry_file)

    def get_model_metadata(self, model_name: str) -> Optional[ModelMetadata]:
        """Fetch metadata for a registered model."""
        registry = self.list_models()
        if model_name in registry:
            return ModelMetadata(**registry[model_name])
        return None

    def list_models(self) -> Dict[str, Dict[str, Any]]:
        """List all models currently in the registry file."""
        if not self.registry_file.exists():
            return {}
        try:
            with open(self.registry_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error("Failed to read model registry: %s", str(e))
            return {}

    def get_status(self) -> Dict[str, Any]:
        """Summary status of registered models."""
        models = self.list_models()
        return {
            "total_models": len(models),
            "registry_path": str(self.registry_file),
            "models": models
        }
