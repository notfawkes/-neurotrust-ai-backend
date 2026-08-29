"""FastAPI route handlers for NeuroTrust AI Intelligence endpoints."""

import logging
from typing import Any, Dict, List
from fastapi import APIRouter, HTTPException, status
import pandas as pd

from app.config import settings
from app.data.pipeline import DataPipeline
from app.data.normalizers.market import MarketNormalizer
from app.data.normalizers.options import OptionsNormalizer
from app.data.normalizers.context import ContextNormalizer
from app.features.builder import FeatureBuilder
from app.agents.regime_agent import RegimeAgent
from app.agents.direction_agent import DirectionAgent
from app.agents.volatility_agent import VolatilityAgent
from app.agents.decision_agent import DecisionAgent
from app.agents.explanation_agent import ExplanationAgent
from app.intelligence.options_edge import OptionsEdgeAnalyzer
from app.intelligence.confidence import ConfidenceEngine
from app.intelligence.signal_generator import SignalGenerator
from app.backtesting.engine import BacktestEngine
from app.models.model_registry import ModelRegistry
from app.schemas.requests import (
    AIAnalysisRequest,
    PredictRequest,
    RegimeRequest,
    DirectionRequest,
    VolatilityRequest,
    ExplainRequest,
    BacktestRequest
)
from app.schemas.responses import (
    AIAnalysisResponse,
    RegimeResponse,
    DirectionResponse,
    DirectionProbabilities,
    VolatilityResponse,
    OptionsResponse,
    DecisionResponse,
    ExplanationResponse,
    PredictResponse,
    BacktestResponse,
    ModelStatusResponse,
    HealthResponse
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ai", tags=["AI/ML Intelligence"])

# Instantiate singletons
data_pipeline = DataPipeline()
regime_agent = RegimeAgent()
direction_agent = DirectionAgent()
volatility_agent = VolatilityAgent()
decision_agent = DecisionAgent()
explanation_agent = ExplanationAgent()
model_registry = ModelRegistry()


def _resolve_market_dataframe(symbol: str, raw_bars: List[Any]) -> pd.DataFrame:
    """Helper to normalize provided bars or load normalized historical parquet data."""
    sym = symbol.strip().upper()
    if raw_bars and len(raw_bars) > 0:
        normalized_bars = MarketNormalizer.normalize_records(raw_bars, default_symbol=sym)
        if not normalized_bars:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Provided market bars for {sym} failed validation checks."
            )
        df = pd.DataFrame([b.model_dump() for b in normalized_bars])
    else:
        try:
            df = data_pipeline.load_normalized_market(sym)
        except Exception as e:
            logger.error("Failed to load/fetch market data for %s: %s", sym, str(e))
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Could not load or fetch market data for symbol '{sym}'."
            )

    if df.empty or len(df) < 5:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Insufficient market data length ({len(df)} bars) for feature analysis. Minimum 5 required."
        )

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)


def _resolve_options_list(symbol: str, raw_options: List[Any]):
    """Helper to normalize provided options contracts or load normalized parquet."""
    sym = symbol.strip().upper()
    if raw_options and len(raw_options) > 0:
        return OptionsNormalizer.normalize_records(raw_options, default_symbol=sym)
    try:
        opt_df = data_pipeline.load_normalized_options(sym)
        if not opt_df.empty:
            return OptionsNormalizer.normalize_records(opt_df.to_dict(orient="records"), default_symbol=sym)
    except Exception as e:
        logger.warning("Options retrieval fallback for %s: %s", sym, str(e))
    return []


@router.post("/analyze", response_model=AIAnalysisResponse, summary="Comprehensive Trading Intelligence Analysis")
def analyze_market_and_options(req: AIAnalysisRequest) -> AIAnalysisResponse:
    """End-to-end multi-agent market intelligence pipeline.
    
    Performs:
    1. Validation & Normalization
    2. Feature Engineering
    3. Market Regime Detection
    4. Direction Prediction (with calibrated probabilities)
    5. Volatility Prediction
    6. Options IV/RV Edge Analysis
    7. Multi-Factor Confidence Calibration
    8. Trading Decision Formulation
    9. Canonical Signal Generation
    10. LLM / Deterministic Explainable Reasoning
    """
    sym = req.symbol.strip().upper()
    
    # 1. Resolve Data
    market_df = _resolve_market_dataframe(sym, req.market_data)
    options_contracts = _resolve_options_list(sym, req.options_data)
    
    # Context
    context_df = None
    if req.market_context:
        ctx_norm = ContextNormalizer.normalize_records([req.market_context])
        if ctx_norm:
            context_df = pd.DataFrame([c.model_dump() for c in ctx_norm])

    # 2. Build Features
    features_df = FeatureBuilder.build_features(market_df, context_df=context_df)
    latest_features = features_df.iloc[-1]
    current_price = float(market_df.iloc[-1]["close"])

    # 3. Regime Agent
    regime_out = regime_agent.analyze(latest_features)

    # 4. Direction Agent
    direction_out = direction_agent.analyze(latest_features, regime_label=regime_out.label)

    # 5. Volatility Agent
    volatility_out = volatility_agent.analyze(latest_features)

    # 6. Options Edge Analyzer
    options_edge_out = OptionsEdgeAnalyzer.calculate_edge(
        expected_volatility=volatility_out.expected,
        options_data=options_contracts,
        current_price=current_price
    )

    # 7. Confidence Engine
    conf_out = ConfidenceEngine.calculate_confidence(
        direction_prob=direction_out.confidence,
        regime_conf=regime_out.confidence,
        volatility_conf=volatility_out.confidence,
        regime_label=regime_out.label,
        direction_label=direction_out.prediction
    )

    # 8. Decision Agent
    decision_out = decision_agent.evaluate(
        regime_label=regime_out.label,
        regime_conf=regime_out.confidence,
        direction_label=direction_out.prediction,
        direction_prob=direction_out.confidence,
        probabilities=direction_out.probabilities,
        expected_volatility=volatility_out.expected,
        volatility_edge=options_edge_out["volatility_edge"],
        calibrated_confidence=conf_out.confidence
    )

    # 9. Explanation Agent
    explanation_payload = {
        "symbol": sym,
        "current_price": current_price,
        "regime": {"label": regime_out.label, "confidence": regime_out.confidence},
        "direction": {
            "prediction": direction_out.prediction,
            "confidence": direction_out.confidence,
            "probabilities": direction_out.probabilities
        },
        "volatility": {"expected": volatility_out.expected, "confidence": volatility_out.confidence},
        "options": {
            "implied_volatility": options_edge_out["implied_volatility"],
            "volatility_edge": options_edge_out["volatility_edge"]
        },
        "decision": {
            "action": decision_out.action,
            "confidence": decision_out.confidence,
            "risk": decision_out.risk
        }
    }
    explanation_out = explanation_agent.explain(explanation_payload)

    # 10. Canonical Signal
    signal = SignalGenerator.generate_signal(
        symbol=sym,
        regime_label=regime_out.label,
        regime_conf=regime_out.confidence,
        direction_label=direction_out.prediction,
        direction_prob=direction_out.confidence,
        probabilities=direction_out.probabilities,
        expected_volatility=volatility_out.expected,
        implied_volatility=options_edge_out["implied_volatility"],
        volatility_edge=options_edge_out["volatility_edge"],
        confidence=conf_out.confidence,
        decision_action=decision_out.action,
        risk_level=decision_out.risk,
        reasons=explanation_out.reasons
    )

    return AIAnalysisResponse(
        symbol=sym,
        regime=RegimeResponse(
            label=regime_out.label,
            confidence=regime_out.confidence
        ),
        direction=DirectionResponse(
            prediction=direction_out.prediction,
            confidence=direction_out.confidence,
            probabilities=DirectionProbabilities(**direction_out.probabilities)
        ),
        volatility=VolatilityResponse(
            expected=volatility_out.expected,
            confidence=volatility_out.confidence
        ),
        options=OptionsResponse(
            implied_volatility=options_edge_out["implied_volatility"],
            volatility_edge=options_edge_out["volatility_edge"]
        ),
        decision=DecisionResponse(
            action=decision_out.action,
            confidence=decision_out.confidence,
            risk=decision_out.risk
        ),
        explanation=ExplanationResponse(
            summary=explanation_out.summary,
            reasons=explanation_out.reasons
        ),
        signal=signal
    )


@router.post("/predict", response_model=PredictResponse, summary="Quick Multi-Agent Prediction")
def predict_signals(req: PredictRequest) -> PredictResponse:
    """Run quick consolidated prediction without full options chain payload."""
    sym = req.symbol.strip().upper()
    market_df = _resolve_market_dataframe(sym, req.market_data)
    features_df = FeatureBuilder.build_features(market_df)
    latest_features = features_df.iloc[-1]

    regime_out = regime_agent.analyze(latest_features)
    direction_out = direction_agent.analyze(latest_features, regime_label=regime_out.label)
    volatility_out = volatility_agent.analyze(latest_features)

    conf_out = ConfidenceEngine.calculate_confidence(
        direction_prob=direction_out.confidence,
        regime_conf=regime_out.confidence,
        volatility_conf=volatility_out.confidence,
        regime_label=regime_out.label,
        direction_label=direction_out.prediction
    )

    decision_out = decision_agent.evaluate(
        regime_label=regime_out.label,
        regime_conf=regime_out.confidence,
        direction_label=direction_out.prediction,
        direction_prob=direction_out.confidence,
        probabilities=direction_out.probabilities,
        expected_volatility=volatility_out.expected,
        volatility_edge=0.0,
        calibrated_confidence=conf_out.confidence
    )

    return PredictResponse(
        symbol=sym,
        regime=RegimeResponse(label=regime_out.label, confidence=regime_out.confidence),
        direction=DirectionResponse(
            prediction=direction_out.prediction,
            confidence=direction_out.confidence,
            probabilities=DirectionProbabilities(**direction_out.probabilities)
        ),
        volatility=VolatilityResponse(expected=volatility_out.expected, confidence=volatility_out.confidence),
        decision=DecisionResponse(action=decision_out.action, confidence=decision_out.confidence, risk=decision_out.risk)
    )


@router.post("/regime", response_model=RegimeResponse, summary="Market Regime Detection")
def detect_regime(req: RegimeRequest) -> RegimeResponse:
    """Evaluate market regime for given symbol or bars."""
    sym = req.symbol.strip().upper()
    market_df = _resolve_market_dataframe(sym, req.market_data)
    features_df = FeatureBuilder.build_features(market_df)
    res = regime_agent.analyze(features_df.iloc[-1])
    return RegimeResponse(label=res.label, confidence=res.confidence)


@router.post("/direction", response_model=DirectionResponse, summary="Direction Forecast")
def forecast_direction(req: DirectionRequest) -> DirectionResponse:
    """Evaluate directional forecast for given symbol or bars."""
    sym = req.symbol.strip().upper()
    market_df = _resolve_market_dataframe(sym, req.market_data)
    features_df = FeatureBuilder.build_features(market_df)
    res = direction_agent.analyze(features_df.iloc[-1])
    return DirectionResponse(
        prediction=res.prediction,
        confidence=res.confidence,
        probabilities=DirectionProbabilities(**res.probabilities)
    )


@router.post("/volatility", response_model=VolatilityResponse, summary="Volatility Forecast")
def forecast_volatility(req: VolatilityRequest) -> VolatilityResponse:
    """Evaluate future realized volatility for given symbol or bars."""
    sym = req.symbol.strip().upper()
    market_df = _resolve_market_dataframe(sym, req.market_data)
    features_df = FeatureBuilder.build_features(market_df)
    res = volatility_agent.analyze(features_df.iloc[-1])
    return VolatilityResponse(expected=res.expected, confidence=res.confidence)


@router.post("/explain", response_model=ExplanationResponse, summary="Explain Intelligence")
def explain_signals(req: ExplainRequest) -> ExplanationResponse:
    """Generate LLM or deterministic narrative reasoning for structured signal payload."""
    res = explanation_agent.explain(req.payload)
    return ExplanationResponse(summary=res.summary, reasons=res.reasons)


@router.post("/backtest", response_model=BacktestResponse, summary="Simulate Strategy Backtest")
def run_backtest(req: BacktestRequest) -> BacktestResponse:
    """Run chronological strategy backtest simulation."""
    sym = req.symbol.strip().upper()
    market_df = _resolve_market_dataframe(sym, req.market_data or [])
    engine = BacktestEngine(
        initial_capital=req.initial_capital,
        commission_pct=req.commission_pct,
        slippage_pct=req.slippage_pct
    )
    result = engine.run(market_df, symbol=sym)

    return BacktestResponse(
        symbol=result.symbol,
        start_date=result.start_date,
        end_date=result.end_date,
        initial_capital=result.initial_capital,
        final_capital=result.final_capital,
        metrics=result.metrics,
        trades=[t.model_dump() for t in result.trades],
        equity_curve=result.equity_curve
    )


@router.get("/models/status", response_model=ModelStatusResponse, summary="Model Registry Status")
def get_models_status() -> ModelStatusResponse:
    """Check status of trained models in the registry."""
    status_dict = model_registry.get_status()
    return ModelStatusResponse(
        status="ONLINE",
        mock_mode=settings.USE_MOCK_DATA,
        total_models=status_dict.get("total_models", 0),
        models=status_dict.get("models", {})
    )


@router.get("/health", response_model=HealthResponse, summary="Health Check")
def health_check() -> HealthResponse:
    """Service health and mock mode status check."""
    return HealthResponse(
        status="ok",
        service="neurotrust-ai",
        version="1.0.0",
        mock_mode=settings.USE_MOCK_DATA
    )
