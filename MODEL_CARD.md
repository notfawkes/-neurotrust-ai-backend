# NeuroTrust AI — Model Cards & Quantitative Disclaimers

---

## Important Regulatory & Quantitative Disclaimer

> **DISCLAIMER**: All models in **NeuroTrust AI** produce probabilistic quantitative estimates and hypothesis-driven forecasts. They do **not** constitute financial, investment, legal, or tax advice. Market prices and derivative dynamics are non-stationary and subject to structural regime shifts, black-swan shocks, and liquidity disruptions. Past simulated performance and backtest metrics do not guarantee future performance.

---

## 1. Market Direction Model (`direction_model`)

### 1.1 Purpose
Forecasts the directional movement of a US equity over a 5-trading-day forward horizon, classifying price trajectory into `UP`, `DOWN`, or `NEUTRAL` with calibrated probabilities.

### 1.2 Training Data
- Daily OHLCV bars across major liquid US symbols: `NVDA`, `AAPL`, `MSFT`, `TSLA`, `SPY`, `QQQ`.
- Chronological train/validation splits (80/20 train/val ratio without temporal shuffling).

### 1.3 Features
- **Technical**: SMA (20, 50, 200), EMA (20, 50), RSI(14), MACD(12, 26, 9), MACD Signal, MACD Histogram, ATR(14).
- **Momentum**: Returns (1D, 5D, 10D, 20D), Rate-of-Change, EMA slope, Distance from SMAs.
- **Volatility**: Realized volatility terms (5D, 10D, 20D, 30D), ATR percentage.
- **Volume**: Volume SMA(20), Relative Volume Ratio, Volume percentage changes.
- **Context**: SPY 1D return, QQQ 1D return, VIX level.

### 1.4 Target Definition
$$Return_{5D} = \frac{Close_{t+5}}{Close_t} - 1.0$$
- `UP`: $Return_{5D} > +2.0\%$
- `DOWN`: $Return_{5D} < -2.0\%$
- `NEUTRAL`: $-2.0\% \le Return_{5D} \le +2.0\%$

### 1.5 Algorithm
- `GradientBoostingClassifier` with tree depth 4, 150 estimators, learning rate 0.05, subsample 0.85.

### 1.6 Evaluation Metrics
- Multi-class Accuracy, Weighted F1 Score, Log-Loss calibration.

### 1.7 Limitations & Known Failure Cases
- **Earnings & News Gaps**: Unscheduled corporate announcements or overnight macro news cause discontinuous price jumps outside historical indicator envelopes.
- **Regime Transition Lags**: Sudden reversals after prolonged trends can temporarily produce lagging directional probabilities.

### 1.8 Data Leakage Prevention
- All technical and momentum indicators are strictly backwards-looking ($t \le \text{current timestamp}$). Forward returns are strictly isolated during training target generation.

---

## 2. Market Regime Model (`regime_model`)

### 2.1 Purpose
Identifies the overarching structural market state (`BULLISH`, `BEARISH`, `SIDEWAYS`, `HIGH_VOLATILITY`, `LOW_VOLATILITY`) to contextualize directional signals and calibrate risk.

### 2.2 Algorithm & Features
- Supervised `RandomForestClassifier` trained on trend alignment scores (moving average stack order, RSI bounds) and volatility clustering (realized volatility percentiles and VIX thresholds).
- Statistical deterministic heuristic fallback when ML models are initializing.

### 2.3 Output Schema
- `{"regime": "BULLISH", "confidence": 0.86}`

---

## 3. Realized Volatility Model (`volatility_model`)

### 3.1 Purpose
Predicts annualized forward realized volatility ($\sigma_{expected}$) over a 20-trading-day horizon for comparison against market implied volatility ($\sigma_{implied}$) to uncover options mispricings.

### 3.2 Target Definition
Forward 20-day annualized standard deviation of log returns:
$$\sigma_{20D, t} = \sqrt{252} \times \text{StdDev}\left(\ln\frac{Close_{t+i}}{Close_{t+i-1}}\right)_{i=1}^{20}$$

### 3.3 Algorithm & Features
- `RandomForestRegressor` modeling term structure dispersion across 5D, 10D, 20D, and 30D historical realized volatilities and normalized ATR dispersion.

### 3.4 Evaluation Metrics
- Mean Squared Error (MSE), Root Mean Squared Error (RMSE), $R^2$ Score.
