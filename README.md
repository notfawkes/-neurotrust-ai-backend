# NeuroTrust AI — Quantitative Market Intelligence Service

**NeuroTrust AI** is an independent, production-structured AI/ML intelligence microservice for US stock and options trading analytics. It ingests market and options data, validates financial invariants, constructs deterministic technical and volatility features, executes multi-agent inference (Regime, Direction, Volatility), evaluates options volatility edge, calibrates multi-factor confidence, formulates trading decisions, and delivers explainable signals.

---

## 1. System Architecture & Intelligence Pipeline

```text
Market & Options Data
         ↓
  Data Validation (OHLC bounds, strike/expiry checks, deduplication)
         ↓
  Data Normalization (UTC timestamps, uppercase tickers, standard schemas)
         ↓
  Feature Engineering (SMA/EMA, RSI, MACD, ATR, Momentum, Volatility terms)
         ↓
  Market Regime Detection (BULLISH, BEARISH, SIDEWAYS, HIGH/LOW_VOLATILITY)
         ↓
  Direction Prediction (UP, DOWN, NEUTRAL with calibrated probabilities)
         ↓
  Volatility Prediction (Realized future volatility forecasting)
         ↓
  Options Edge Analysis (Expected Volatility vs Implied Volatility)
         ↓
  Confidence Calibration (Multi-factor agent agreement & certainty)
         ↓
  Decision Agent (BUY, SELL, HOLD, NO_TRADE + Risk tiering)
         ↓
  Signal Generation (Canonical trading intelligence schema)
         ↓
  Explainable Reasoning (OpenAI/OpenRouter compatible LLM with deterministic fallback)
```

---

## 2. Key Features

* **Strict Isolation & Zero Data Leakage**: No provider-specific schemas leak past normalizers; zero future look-ahead in feature construction and backtesting.
* **Multi-Agent Orchestration**: Independent agents for Market Regime, Directional Forecasting, Volatility Modeling, Decision Synthesis, and Natural Language Explainability.
* **Options Volatility Edge**: Real-time comparison of model-predicted future realized volatility against ATM/near-term implied volatility.
* **Deterministic Mock Mode (`USE_MOCK_DATA=true`)**: Complete pipeline operates out-of-the-box without requiring paid third-party API keys.
* **Walk-Forward Validation & Backtesting**: Event-driven backtester tracking equity curves, CAGR, Sharpe, Sortino, Drawdown, and Win Rates against benchmarks.

---

## 3. Technology Stack

* **Language**: Python 3.11+
* **Web Framework**: FastAPI, Uvicorn
* **Data Schemas & Validation**: Pydantic v2, Pydantic-Settings
* **Data Manipulation & Storage**: pandas, NumPy, PyArrow (Parquet), JSON
* **Machine Learning**: scikit-learn (RandomForest, GradientBoosting, Ridge), XGBoost
* **Model Serialization**: joblib
* **HTTP & LLM**: httpx, OpenAI-compatible JSON endpoint integration
* **Testing**: pytest, pytest-asyncio

---

## 4. Repository Structure

```text
neurotrust-ai/
│
├── app/
│   ├── main.py                     # FastAPI application entrypoint & lifespan
│   ├── config.py                   # Pydantic environment configuration
│   ├── api/
│   │   └── routes.py               # REST API endpoints (/ai/analyze, /ai/predict, etc.)
│   ├── data/
│   │   ├── clients/alpha_vantage.py# Alpha Vantage API adapter & synthetic generator
│   │   ├── models/                 # Canonical Pydantic data models (market, options, context)
│   │   ├── normalizers/            # Feed normalizers (market, options, context)
│   │   ├── validators/             # Strict financial invariant validators
│   │   └── pipeline.py             # Data ingestion and Parquet persistence pipeline
│   ├── features/
│   │   ├── technical.py            # Moving averages, RSI, MACD, ATR
│   │   ├── momentum.py             # Multi-horizon returns, MA distance, slopes
│   │   ├── volatility.py           # Historical rolling annualized volatility terms
│   │   ├── volume.py               # Volume SMA, volume ratio, volume changes
│   │   └── builder.py              # Unified leak-free feature builder & label generator
│   ├── models/
│   │   ├── regime_model.py         # Regime detection model & heuristics
│   │   ├── direction_model.py      # Directional classifier with calibrated probabilities
│   │   ├── volatility_model.py     # Realized volatility regressor
│   │   └── model_registry.py       # Model catalog, metadata, and version tracking
│   ├── agents/
│   │   ├── regime_agent.py         # Regime detection agent
│   │   ├── direction_agent.py      # Direction forecasting agent
│   │   ├── volatility_agent.py     # Volatility forecasting agent
│   │   ├── decision_agent.py       # Action recommendation agent (BUY/SELL/HOLD/NO_TRADE)
│   │   └── explanation_agent.py    # LLM/Rule explainability agent
│   ├── intelligence/
│   │   ├── options_edge.py         # Expected Volatility vs Implied Volatility edge analyzer
│   │   ├── confidence.py           # Multi-factor confidence calibration engine
│   │   └── signal_generator.py     # Canonical trading intelligence signal generator
│   ├── backtesting/
│   │   ├── engine.py               # Event-driven backtesting simulation engine
│   │   ├── metrics.py              # Sharpe, Sortino, Drawdown, Win Rate metrics
│   │   └── walk_forward.py         # Chronological out-of-sample walk-forward validator
│   └── schemas/
│       ├── requests.py             # Input request Pydantic schemas
│       └── responses.py            # Output response Pydantic schemas
│
├── scripts/
│   ├── download_market_data.py     # Download raw market/options JSON
│   ├── normalize_data.py           # Normalize and validate raw JSON into Parquet
│   ├── build_features.py           # Generate precomputed feature matrices
│   ├── train_direction.py          # Train direction model
│   ├── train_regime.py             # Train regime model
│   ├── train_volatility.py         # Train volatility model
│   └── run_backtest.py             # Run backtests or walk-forward evaluations
│
├── data/
│   ├── raw/alpha_vantage/          # Original raw JSON payloads (stocks/ & options/)
│   ├── normalized/                 # Validated Parquet tables (market/ & options/)
│   └── processed/                  # Precomputed feature Parquet files
│
├── models/
│   ├── direction/                  # Serialized direction models
│   ├── regime/                     # Serialized regime models
│   └── volatility/                 # Serialized volatility models
│
├── tests/                          # Pytest unit & integration test suite
├── .env.example                    # Environment variable template
├── requirements.txt                # Python package dependencies
├── ARCHITECTURE.md                 # System architecture documentation & ASCII diagrams
├── DATA_CONTRACT.md                # API input/output interface specifications
├── MODEL_CARD.md                   # Model descriptions, limitations, and safety cards
└── IMPORTS.md                      # Detailed import dependencies and rationale
```

---

## 5. Installation & Setup

### 1. Create Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```

To run with live providers, populate:
```env
ALPHA_VANTAGE_API_KEY=your_alpha_vantage_key
OPENAI_API_KEY=your_openai_or_openrouter_key
OPENAI_BASE_URL=https://openrouter.ai/api/v1
OPENAI_MODEL=gpt-4o-mini
USE_MOCK_DATA=false
```

*(If `USE_MOCK_DATA=true`, all external API calls are safely replaced by deterministic synthetic financial generators).*

---

## 6. CLI Execution Commands

### Data Pipeline
```bash
# Ingest raw market & options data
python scripts/download_market_data.py --symbol NVDA

# Normalize raw data into validated Parquet files
python scripts/normalize_data.py --symbol NVDA

# Build features matrix
python scripts/build_features.py --symbol NVDA
```

### Model Training
```bash
# Train Direction Classifier (UP / DOWN / NEUTRAL)
python scripts/train_direction.py

# Train Regime Classifier
python scripts/train_regime.py

# Train Volatility Regressor
python scripts/train_volatility.py
```

### Backtesting & Walk-Forward Validation
```bash
# Run strategy backtest simulation on NVDA
python scripts/run_backtest.py --symbol NVDA

# Run chronological Walk-Forward Validation
python scripts/run_backtest.py --symbol NVDA --walk-forward
```

### Start API Server
```bash
uvicorn app.main:app --reload --port 8001
```

### Run Tests
```bash
pytest
```

---

## 7. Primary API Endpoint: `POST /ai/analyze`

### Example Request
```http
POST /ai/analyze HTTP/1.1
Host: localhost:8001
Content-Type: application/json

{
  "symbol": "NVDA",
  "timeframe": "1d",
  "market_data": [],
  "options_data": []
}
```

### Example Response
```json
{
  "symbol": "NVDA",
  "regime": {
    "label": "BULLISH",
    "confidence": 0.86
  },
  "direction": {
    "prediction": "UP",
    "confidence": 0.87,
    "probabilities": {
      "up": 0.87,
      "down": 0.08,
      "neutral": 0.05
    }
  },
  "volatility": {
    "expected": 0.35,
    "confidence": 0.79
  },
  "options": {
    "implied_volatility": 0.24,
    "volatility_edge": 0.11
  },
  "decision": {
    "action": "BUY",
    "confidence": 0.87,
    "risk": "LOW"
  },
  "explanation": {
    "summary": "NVDA exhibits a BULLISH regime with BUY signal recommendation. Directional probability favors UP (87.0%) under low risk conditions.",
    "reasons": [
      "Market structure classified as BULLISH (confidence: 86.0%).",
      "Directional probability distribution: Up 87.0%, Down 8.0%, Neutral 5.0%.",
      "Options volatility edge is +11.0% (Expected: 35.0% vs Implied: 24.0%), indicating implied volatility is trading at a relative discount.",
      "Action 'BUY' selected based on multi-model alignment with overall risk assessed as LOW."
    ]
  },
  "signal": {
    "symbol": "NVDA",
    "action": "BUY",
    "confidence": 0.87,
    "expected_return": 0.032,
    "expected_volatility": 0.35,
    "implied_volatility": 0.24,
    "volatility_edge": 0.11,
    "regime": "BULLISH",
    "risk": "LOW",
    "reasons": [
      "Market structure classified as BULLISH (confidence: 86.0%).",
      "Directional probability distribution: Up 87.0%, Down 8.0%, Neutral 5.0%.",
      "Options volatility edge is +11.0% (Expected: 35.0% vs Implied: 24.0%), indicating implied volatility is trading at a relative discount."
    ]
  }
}
```
