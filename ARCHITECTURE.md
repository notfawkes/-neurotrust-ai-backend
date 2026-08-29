# NeuroTrust AI — Architecture & System Design

This document details the architectural blueprint, data flow, agent interactions, and design decisions of the **NeuroTrust AI** market intelligence service.

---

## 1. System Architecture Diagram

```text
+---------------------------------------------------------------------------------------------------+
|                                      EXTERNAL INGESTION & DATA                                    |
+---------------------------------------------------------------------------------------------------+
       |                                                                     |
       v (Stock OHLCV)                                                       v (Options Chain)
[Alpha Vantage Client / Mock]                                         [Alpha Vantage Client / Mock]
       |                                                                     |
       v                                                                     v
 [Raw JSON Store]                                                      [Raw JSON Store]
 (data/raw/alpha_vantage/stocks/{SYM}.json)                            (data/raw/alpha_vantage/options/{SYM}.json)
       |                                                                     |
       +----------------------------------+----------------------------------+
                                          |
                                          v
                              +-----------------------+
                              |   MarketValidator     | <--- Financial Invariants:
                              |   & Normalizers       |      * open/high/low/close > 0, vol >= 0
                              +-----------------------+      * high >= max(O,C,L), low <= min(O,C,H)
                                          |                  * strike > 0, expiration >= timestamp
                                          v
                              +-----------------------+
                              |   Parquet Storage     |
                              |  (data/normalized/)   |
                              +-----------------------+
                                          |
+-----------------------------------------v---------------------------------------------------------+
|                                    FEATURE PIPELINE                                               |
+---------------------------------------------------------------------------------------------------+
|  FeatureBuilder (Strict historical windows, zero look-ahead bias)                                |
|  - Technical Indicators: SMA(20,50,200), EMA(20,50), RSI(14), MACD(12,26,9), ATR(14)             |
|  - Momentum: Returns (1D, 5D, 10D, 20D), ROC, EMA slopes, Price distance from SMAs                |
|  - Volatility: Rolling annualized volatility (5D, 10D, 20D, 30D), ATR %, Vol term changes        |
|  - Volume: Volume SMA(20), Volume Ratio (vol/vol_sma), Volume % change                            |
|  - Market Context: SPY return, QQQ return, VIX level                                              |
+---------------------------------------------------------------------------------------------------+
                                          |
+-----------------------------------------v---------------------------------------------------------+
|                                    MULTI-AGENT SYSTEM                                             |
+---------------------------------------------------------------------------------------------------+
|                                                                                                   |
|  +--------------------+         +--------------------+         +--------------------+             |
|  |    RegimeAgent     |         |   DirectionAgent   |         |  VolatilityAgent   |             |
|  | (RegimeModel - RF) |         | (DirectionModel-GB)|         | (VolatilityModel)  |             |
|  +--------------------+         +--------------------+         +--------------------+             |
|            |                              |                              |                        |
|            | label: BULLISH               | pred: UP                     | exp_vol: 35.0%         |
|            | conf: 0.86                   | probs: {up:.87,dn:.08,nt:.05}| conf: 0.79             |
|            |                              |                              |                        |
|            +------------------------------+------------------------------+                        |
|                                           |                                                       |
|                                           v                                                       |
|                         +-----------------------------------+                                     |
|                         |    OptionsEdgeAnalyzer            | <--- ATM / Near-Term IV (24.0%)     |
|                         |    Edge = ExpVol - ImpVol (+11.0%)|                                     |
|                         +-----------------------------------+                                     |
|                                           |                                                       |
|                                           v                                                       |
|                         +-----------------------------------+                                     |
|                         |    ConfidenceEngine               | <--- Direction Prob (0.87)          |
|                         |    Multi-Factor Calibration       |      Regime Conf (0.86)             |
|                         |    Score: 0.87 (HIGH)             |      Model Agreement Bonus (1.0)    |
|                         +-----------------------------------+                                     |
|                                           |                                                       |
|                                           v                                                       |
|                         +-----------------------------------+                                     |
|                         |    DecisionAgent                  |                                     |
|                         |    Action: BUY                    |                                     |
|                         |    Risk: LOW                      |                                     |
|                         +-----------------------------------+                                     |
|                                           |                                                       |
|                                           v                                                       |
|                         +-----------------------------------+                                     |
|                         |    ExplanationAgent               | <--- OpenAI-compatible LLM          |
|                         |    Structured Narrative Reasoning |      (Deterministic rule fallback)  |
|                         +-----------------------------------+                                     |
|                                           |                                                       |
|                                           v                                                       |
|                         +-----------------------------------+                                     |
|                         |    SignalGenerator                |                                     |
|                         |    Canonical Trading Signal       |                                     |
|                         +-----------------------------------+                                     |
+---------------------------------------------------------------------------------------------------+
                                          |
                                          v
+---------------------------------------------------------------------------------------------------+
|                               FASTAPI INTELLIGENCE SERVICE LAYER                                  |
|   POST /ai/analyze | POST /ai/predict | POST /ai/regime | POST /ai/direction | POST /ai/volatility|
|   POST /ai/explain | POST /ai/backtest | GET /ai/models/status | GET /ai/health                   |
+---------------------------------------------------------------------------------------------------+
```

---

## 2. Core Architectural Components

### 2.1 Ingestion & Raw Persistence
- External provider adapters (Alpha Vantage) are strictly isolated inside `app/data/clients/alpha_vantage.py`.
- In raw ingestion mode, all responses are persisted verbatim to `data/raw/alpha_vantage/stocks/{symbol}.json` and `data/raw/alpha_vantage/options/{symbol}.json` before any parsing occurs. This enables offline re-normalization and guarantees reproducibility.

### 2.2 Normalization & Validation Layer
- `MarketNormalizer` and `OptionsNormalizer` convert raw payloads into canonical Pydantic objects (`MarketData`, `OptionsData`, `MarketContext`).
- All timestamps are coerced to UTC.
- `MarketValidator` enforces mathematical and financial invariants:
  - $Open > 0, High > 0, Low > 0, Close > 0, Volume \ge 0$
  - $High \ge \max(Open, Close, Low)$ and $Low \le \min(Open, Close, High)$
  - $Strike > 0$, $Expiration \ge Timestamp$, $OptionType \in \{CALL, PUT\}$
  - Deduplication across `(symbol, timestamp)` and `(symbol, strike, expiration, type)`.
- Validated records are stored in columnar Parquet files (`data/normalized/`).

### 2.3 Feature Engineering & Leakage Prevention
- `FeatureBuilder` unifies technical, momentum, volatility, and volume indicators.
- **Zero Look-Ahead Principle**: Features at index $t$ are calculated strictly using information $x_{\le t}$. Forward targets for supervised training are computed via future shifts $x_{t+h}$ but are strictly sequestered from the feature matrix $X$.
- Canonical feature columns (`CANONICAL_FEATURE_COLS`) guarantee feature alignment between offline model training and online API inference.

### 2.4 Multi-Agent Hierarchy
1. **Regime Agent**: Identifies underlying macroeconomic/structural market regime (`BULLISH`, `BEARISH`, `SIDEWAYS`, `HIGH_VOLATILITY`, `LOW_VOLATILITY`).
2. **Direction Agent**: Produces probabilistic classification across `UP`, `DOWN`, and `NEUTRAL`.
3. **Volatility Agent**: Predicts forward realized annualized volatility over a configurable horizon.
4. **Options Edge Analyzer**: Computes the spread between predicted realized volatility and market implied volatility ($Edge = \sigma_{expected} - \sigma_{implied}$).
5. **Confidence Engine**: Synthesizes agent confidences, directional strength, and cross-model agreement into a calibrated confidence score ($0.0 \dots 1.0$) and tier (`HIGH`, `MEDIUM`, `LOW`).
6. **Decision Agent**: Synthesizes model outputs into actionable trade actions (`BUY`, `SELL`, `HOLD`, `NO_TRADE`) and risk ratings (`LOW`, `MEDIUM`, `HIGH`) without executing orders.
7. **Explanation Agent**: Takes structured numerical outputs and generates concise, factual explanations via an OpenAI-compatible LLM endpoint or a deterministic fallback rule engine.

### 2.5 Backtesting & Walk-Forward Validation
- `BacktestEngine`: Event-driven backtester evaluating signals bar-by-bar, accounting for slippage, transaction commissions, and position sizing.
- `WalkForwardValidator`: Sequentially shifts rolling train ($T_{train}$) and out-of-sample test ($T_{test}$) windows chronologically, testing model stability and out-of-sample Sharpe, Win Rate, and Drawdown.
