# NeuroTrust AI — Data Contract & Integration Specification

This document provides the definitive schema definitions for the **NeuroTrust AI** service. This contract must be referenced by the main FastAPI application backend when consuming `/ai/*` endpoints.

---

## 1. Input Data Models

### 1.1 `MarketData`
Represents a single historical OHLCV market bar.

| Field | Type | Required | Meaning | Example |
| :--- | :--- | :--- | :--- | :--- |
| `timestamp` | `datetime` (UTC ISO-8601) | Yes | Observation timestamp in UTC | `"2026-08-28T16:00:00Z"` |
| `symbol` | `string` | Yes | Ticker symbol (uppercase) | `"NVDA"` |
| `open` | `float` | Yes | Opening price ($>0$) | `120.50` |
| `high` | `float` | Yes | Highest price during bar ($>0$) | `125.00` |
| `low` | `float` | Yes | Lowest price during bar ($>0$) | `119.80` |
| `close` | `float` | Yes | Closing price ($>0$) | `124.20` |
| `volume` | `float` | Yes | Trading volume ($\ge 0$) | `15420000.0` |

---

### 1.2 `OptionsData`
Represents an individual options contract snapshot.

| Field | Type | Required | Meaning | Example |
| :--- | :--- | :--- | :--- | :--- |
| `timestamp` | `datetime` (UTC ISO-8601) | Yes | Snapshot timestamp | `"2026-08-28T16:00:00Z"` |
| `underlying_symbol`| `string` | Yes | Underlying ticker symbol | `"NVDA"` |
| `expiration` | `datetime` (UTC ISO-8601) | Yes | Contract expiration date | `"2026-09-18T16:00:00Z"` |
| `strike` | `float` | Yes | Strike price ($>0$) | `125.00` |
| `option_type` | `string` (`CALL` \| `PUT`) | Yes | Option contract type | `"CALL"` |
| `bid` | `float` \| `null` | Optional | Highest bid price | `4.50` |
| `ask` | `float` \| `null` | Optional | Lowest ask price | `4.70` |
| `last_price` | `float` \| `null` | Optional | Last traded contract price | `4.60` |
| `volume` | `float` \| `null` | Optional | Contract trading volume | `1200.0` |
| `open_interest` | `float` \| `null` | Optional | Contract open interest | `5000.0` |
| `implied_volatility`| `float` \| `null` | Optional | Annualized implied volatility | `0.32` |
| `delta` | `float` \| `null` | Optional | Option Delta | `0.52` |
| `gamma` | `float` \| `null` | Optional | Option Gamma | `0.02` |
| `theta` | `float` \| `null` | Optional | Option Theta | `-0.05` |
| `vega` | `float` \| `null` | Optional | Option Vega | `0.15` |

---

### 1.3 `MarketContext`
Macro market benchmark and volatility context.

| Field | Type | Required | Meaning | Example |
| :--- | :--- | :--- | :--- | :--- |
| `timestamp` | `datetime` (UTC ISO-8601) | Yes | Observation timestamp | `"2026-08-28T16:00:00Z"` |
| `spy_return` | `float` \| `null` | Optional | SPY 1-day benchmark return | `0.0045` |
| `qqq_return` | `float` \| `null` | Optional | QQQ 1-day benchmark return | `0.0072` |
| `vix` | `float` \| `null` | Optional | CBOE Volatility Index (VIX) | `16.40` |

---

## 2. Primary API Request & Response Contracts

### 2.1 `AIAnalysisRequest` (`POST /ai/analyze`)

```json
{
  "symbol": "NVDA",
  "timeframe": "1d",
  "market_data": [
    {
      "timestamp": "2026-08-28T00:00:00Z",
      "open": 120.50,
      "high": 125.00,
      "low": 119.80,
      "close": 124.20,
      "volume": 15000000
    }
  ],
  "options_data": [
    {
      "timestamp": "2026-08-28T00:00:00Z",
      "underlying_symbol": "NVDA",
      "expiration": "2026-09-18T00:00:00Z",
      "strike": 125.0,
      "option_type": "CALL",
      "implied_volatility": 0.24
    }
  ],
  "market_context": {
    "timestamp": "2026-08-28T00:00:00Z",
    "spy_return": 0.005,
    "qqq_return": 0.008,
    "vix": 16.5
  }
}
```

*Note: If `market_data` or `options_data` are omitted or passed as empty arrays `[]`, the service automatically loads persisted normalized parquet data or generates realistic mock data.*

---

### 2.2 `AIAnalysisResponse` (`POST /ai/analyze`)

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

---

## 3. Canonical Signal Contract (`signal`)

The `signal` object represents the standardized trading intelligence signal:

| Field | Type | Meaning | Allowed Values |
| :--- | :--- | :--- | :--- |
| `symbol` | `string` | Ticker symbol | e.g. `"NVDA"` |
| `action` | `string` | Recommended trading stance | `"BUY"`, `"SELL"`, `"HOLD"`, `"NO_TRADE"` |
| `confidence` | `float` | Calibrated certainty ($0.0 \dots 1.0$) | e.g. `0.87` |
| `expected_return` | `float` | Projected return over 5-day horizon | e.g. `0.032` (+3.2%) |
| `expected_volatility` | `float` | Predicted annualized realized volatility | e.g. `0.35` (35%) |
| `implied_volatility` | `float` | Current options implied volatility | e.g. `0.24` (24%) |
| `volatility_edge` | `float` | Realized minus Implied Volatility | e.g. `0.11` (+11% edge) |
| `regime` | `string` | Detected macroeconomic regime | `"BULLISH"`, `"BEARISH"`, `"SIDEWAYS"`, `"HIGH_VOLATILITY"`, `"LOW_VOLATILITY"` |
| `risk` | `string` | Assessed risk profile | `"LOW"`, `"MEDIUM"`, `"HIGH"` |
| `reasons` | `list[string]` | Analytical justifications | List of bullet points |
