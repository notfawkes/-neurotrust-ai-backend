"""Application configuration module for NeuroTrust AI."""

import os
from pathlib import Path
from typing import List, Optional
from pydantic import Field
try:
    from pydantic_settings import BaseSettings, SettingsConfigDict
except ImportError:
    from pydantic import BaseModel as BaseSettings  # fallback
    SettingsConfigDict = None

# Root directory of the repository
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Core settings and environment configuration."""
    if SettingsConfigDict is not None:
        model_config = SettingsConfigDict(
            env_file=str(BASE_DIR / ".env"),
            env_file_encoding="utf-8",
            extra="ignore"
        )

    # API Keys & External Providers
    ALPHA_VANTAGE_API_KEY: Optional[str] = Field(default=None, description="Alpha Vantage API key")
    OPENAI_API_KEY: Optional[str] = Field(default=None, description="OpenAI / OpenRouter API Key")
    OPENAI_BASE_URL: str = Field(default="https://openrouter.ai/api/v1", description="OpenAI-compatible API Base URL")
    OPENAI_MODEL: str = Field(default="gpt-4o-mini", description="Model name for reasoning/explanation layer")

    # Mock Mode
    USE_MOCK_DATA: bool = Field(default=True, description="When True, allows running full pipeline with mock/synthetic data")

    # Path Settings
    BASE_DIR: Path = BASE_DIR
    DATA_RAW_DIR: Path = BASE_DIR / "data" / "raw" / "alpha_vantage"
    DATA_NORMALIZED_DIR: Path = BASE_DIR / "data" / "normalized"
    DATA_PROCESSED_DIR: Path = BASE_DIR / "data" / "processed"
    MODELS_DIR: Path = BASE_DIR / "models"

    # Default Model Artifact Paths
    DIRECTION_MODEL_PATH: Optional[str] = Field(default=None, description="Custom path to direction model artifact")
    REGIME_MODEL_PATH: Optional[str] = Field(default=None, description="Custom path to regime model artifact")
    VOLATILITY_MODEL_PATH: Optional[str] = Field(default=None, description="Custom path to volatility model artifact")

    # Initial Supported Symbol Universe
    SUPPORTED_SYMBOLS: List[str] = ["NVDA", "AAPL", "MSFT", "TSLA", "SPY", "QQQ"]

    # Server Configuration
    HOST: str = "0.0.0.0"
    PORT: int = 8001
    LOG_LEVEL: str = "INFO"


settings = Settings()
