# NeuroTrust AI — Module Imports & Dependency Architecture

This document catalogs every module in **NeuroTrust AI**, detailing both external third-party and internal package imports alongside the architectural rationale for each dependency.

---

## 1. Core Application & API

### `app/main.py`
* **External Imports**:
  * `logging`: Structured standard-library logging.
  * `contextlib.asynccontextmanager`: Modern FastAPI lifespan handler for startup/shutdown events.
  * `fastapi.FastAPI`: Core web application framework.
  * `fastapi.middleware.cors.CORSMiddleware`: Cross-Origin Resource Sharing for frontend/backend integration.
* **Internal Imports**:
  * `app.config.settings`: Global application settings.
  * `app.api.routes.router`: Sub-router mounting all `/ai/*` routes.
* **Purpose**: Primary service entrypoint and server lifecycle orchestration.

---

### `app/config.py`
* **External Imports**:
  * `os`, `pathlib.Path`: Filesystem path resolution.
  * `pydantic.Field`: Field descriptors and validation metadata.
  * `pydantic_settings.BaseSettings`, `SettingsConfigDict`: Environment variable parsing from `.env`.
* **Purpose**: Centralized type-safe application configuration.

---

### `app/api/routes.py`
* **External Imports**:
  * `logging`: Operational logging.
  * `fastapi.APIRouter`, `fastapi.HTTPException`, `fastapi.status`: Route definitions and error handling.
  * `pandas`: DataFrame transformations.
* **Internal Imports**:
  * `app.config.settings`: Configuration flags (e.g. `USE_MOCK_DATA`).
  * `app.data.pipeline.DataPipeline`: Data loading and ingestion.
  * `app.data.normalizers.*`: Payload sanitization into canonical models.
  * `app.features.builder.FeatureBuilder`: Multi-factor feature engineering.
  * `app.agents.*`: Regime, Direction, Volatility, Decision, and Explanation agents.
  * `app.intelligence.*`: Confidence calibration, options edge, and signal generation.
  * `app.backtesting.engine.BacktestEngine`: Backtest simulation.
  * `app.models.model_registry.ModelRegistry`: Model status inspection.
  * `app.schemas.requests.*`, `app.schemas.responses.*`: Pydantic contract validation.
* **Purpose**: REST endpoint controllers exposing intelligence to external services.

---

## 2. Data Layer

### `app/data/clients/alpha_vantage.py`
* **External Imports**:
  * `json`, `logging`, `math`, `random`, `datetime`, `pathlib.Path`: Standard library utilities.
  * `httpx`: Async/sync HTTP client for external API requests.
* **Internal Imports**:
  * `app.config.settings`: API credentials and directory configuration.
* **Purpose**: Isolated Alpha Vantage adapter with raw JSON persistence and synthetic mock generator.

---

### `app/data/models/market.py`
* **External Imports**:
  * `datetime.datetime`, `datetime.timezone`: UTC time management.
  * `pydantic.BaseModel`, `pydantic.Field`, `pydantic.field_validator`: Canonical schema definitions.
* **Purpose**: Pydantic model for standard OHLCV equity bar.

---

### `app/data/models/options.py`
* **External Imports**:
  * `datetime.datetime`, `datetime.timezone`: Expiration and snapshot timestamps.
  * `typing.Optional`, `typing.Literal`: Contract type annotations.
  * `pydantic.BaseModel`, `pydantic.Field`, `pydantic.field_validator`: Options schema definitions.
* **Purpose**: Canonical model for individual options derivative contract.

---

### `app/data/models/context.py`
* **External Imports**:
  * `datetime.datetime`, `datetime.timezone`, `typing.Optional`: Timestamps and floats.
  * `pydantic.BaseModel`, `pydantic.Field`, `pydantic.field_validator`: Context schema.
* **Purpose**: Canonical model for SPY, QQQ, and VIX market benchmark context.

---

### `app/data/validators/market.py`
* **External Imports**:
  * `logging`, `typing.*`, `pydantic.BaseModel`, `pydantic.Field`: Structured validation errors.
* **Internal Imports**:
  * `app.data.models.market.MarketData`, `app.data.models.options.OptionsData`: Target schemas.
* **Purpose**: Enforces financial invariants (OHLC bounds, strike/expiry logic, deduplication).

---

### `app/data/normalizers/market.py`
* **External Imports**:
  * `logging`, `datetime.*`, `typing.*`: Type casting and UTC standardization.
* **Internal Imports**:
  * `app.data.models.market.MarketData`: Target output model.
  * `app.data.validators.market.MarketValidator`: Data validation.
* **Purpose**: Ingests vendor-specific payloads (Alpha Vantage, dicts) and returns valid `MarketData`.

---

### `app/data/normalizers/options.py`
* **External Imports**:
  * `logging`, `datetime.*`, `typing.*`: Type casting.
* **Internal Imports**:
  * `app.data.models.options.OptionsData`: Target output model.
  * `app.data.validators.market.MarketValidator`: Data validation.
* **Purpose**: Parses options chains into valid `OptionsData`.

---

### `app/data/normalizers/context.py`
* **External Imports**:
  * `logging`, `datetime.*`, `typing.*`: Type casting.
* **Internal Imports**:
  * `app.data.models.context.MarketContext`: Target output model.
* **Purpose**: Normalizes macro index and volatility benchmarks.

---

### `app/data/pipeline.py`
* **External Imports**:
  * `logging`, `pathlib.Path`, `typing.*`, `pandas`: Parquet I/O and tabular transformations.
* **Internal Imports**:
  * `app.config.settings`: Storage path resolutions.
  * `app.data.clients.alpha_vantage.AlphaVantageClient`: Provider fetching.
  * `app.data.models.*`: Data models.
  * `app.data.normalizers.*`: Normalizers.
* **Purpose**: End-to-end ingestion, raw storage, normalization, and Parquet persistence coordinator.

---

## 3. Feature Engineering

### `app/features/technical.py`
* **External Imports**:
  * `numpy`, `pandas`: Moving averages, RSI, MACD, and True Range indicator math.
* **Purpose**: Pure numerical technical indicators without lookahead.

---

### `app/features/momentum.py`
* **External Imports**:
  * `numpy`, `pandas`: Return calculations and price distance metrics.
* **Purpose**: Multi-horizon returns (1D, 5D, 10D, 20D), momentum oscillators, EMA slopes.

---

### `app/features/volatility.py`
* **External Imports**:
  * `numpy`, `pandas`: Rolling annualized standard deviations and ATR dispersion.
* **Purpose**: Historical realized volatility terms and volatility change rates.

---

### `app/features/volume.py`
* **External Imports**:
  * `numpy`, `pandas`: Volume moving averages and relative liquidity ratios.
* **Purpose**: Volume moving averages and volume change percentages.

---

### `app/features/builder.py`
* **External Imports**:
  * `logging`, `typing.*`, `numpy`, `pandas`: Unified feature alignment.
* **Internal Imports**:
  * `app.features.technical.*`, `app.features.momentum.*`, `app.features.volatility.*`, `app.features.volume.*`: Sub-feature calculators.
* **Purpose**: Centralized deterministic feature builder and training label generator.

---

## 4. Models & Machine Learning

### `app/models/regime_model.py`
* **External Imports**:
  * `logging`, `pathlib.Path`, `typing.*`, `numpy`, `pandas`, `joblib`: Model serialization.
  * `sklearn.ensemble.RandomForestClassifier`: Supervised regime classification.
* **Purpose**: Identifies structural market regimes.

---

### `app/models/direction_model.py`
* **External Imports**:
  * `logging`, `pathlib.Path`, `typing.*`, `numpy`, `pandas`, `joblib`: Model serialization.
  * `sklearn.ensemble.GradientBoostingClassifier`, `sklearn.metrics.*`: Classifier and evaluation.
* **Purpose**: Predicts UP, DOWN, NEUTRAL with calibrated probabilities.

---

### `app/models/volatility_model.py`
* **External Imports**:
  * `logging`, `pathlib.Path`, `typing.*`, `numpy`, `pandas`, `joblib`: Model serialization.
  * `sklearn.ensemble.RandomForestRegressor`, `sklearn.metrics.*`: Volatility regression.
* **Purpose**: Predicts future realized annualized volatility.

---

### `app/models/model_registry.py`
* **External Imports**:
  * `json`, `logging`, `datetime.*`, `pathlib.Path`, `typing.*`, `pydantic.*`: Metadata catalog.
* **Internal Imports**:
  * `app.config.settings`: Storage path.
* **Purpose**: Tracks model artifacts, versioning, training dates, features, and metrics.

---

## 5. Agents & Trading Intelligence

### `app/agents/regime_agent.py`, `direction_agent.py`, `volatility_agent.py`
* **External Imports**:
  * `logging`, `typing.*`, `pandas`, `pydantic.BaseModel`: Structured output schemas.
* **Internal Imports**:
  * `app.models.*`: Underlying ML models.
* **Purpose**: Encapsulate independent agent evaluation logic.

---

### `app/agents/decision_agent.py`
* **External Imports**:
  * `logging`, `typing.*`, `pydantic.BaseModel`: Decision schemas.
* **Purpose**: Formulates BUY, SELL, HOLD, NO_TRADE recommendations without order execution.

---

### `app/agents/explanation_agent.py`
* **External Imports**:
  * `json`, `logging`, `typing.*`, `httpx`, `pydantic.*`: HTTP LLM requests & schemas.
* **Internal Imports**:
  * `app.config.settings`: API endpoints and model settings.
* **Purpose**: OpenAI-compatible LLM explainability with deterministic fallback.

---

### `app/intelligence/options_edge.py`, `confidence.py`, `signal_generator.py`
* **External Imports**:
  * `logging`, `typing.*`, `numpy`, `pydantic.*`: Math and schema representations.
* **Internal Imports**:
  * `app.data.models.options.OptionsData`: Contract inputs.
* **Purpose**: Options volatility edge, multi-factor confidence calibration, canonical signal generation.

---

## 6. Backtesting & Walk-Forward Validation

### `app/backtesting/metrics.py`
* **External Imports**:
  * `logging`, `typing.*`, `numpy`, `pandas`, `pydantic.*`: Metric calculations.
* **Purpose**: Computes Sharpe, Sortino, Drawdown, Win Rate, Profit Factor, CAGR.

---

### `app/backtesting/engine.py`
* **External Imports**:
  * `logging`, `typing.*`, `numpy`, `pandas`, `pydantic.*`: Event-driven simulation.
* **Internal Imports**:
  * `app.features.builder.FeatureBuilder`, `app.agents.*`, `app.intelligence.*`, `app.backtesting.metrics.*`.
* **Purpose**: Chronological backtest simulation with transaction costs and slippage.

---

### `app/backtesting/walk_forward.py`
* **External Imports**:
  * `logging`, `typing.*`, `numpy`, `pandas`, `pydantic.*`: Rolling window validation.
* **Internal Imports**:
  * `app.features.builder.FeatureBuilder`, `app.models.direction_model.DirectionModel`, `app.backtesting.engine.BacktestEngine`.
* **Purpose**: Rolling train/test walk-forward validation preventing temporal data leakage.
