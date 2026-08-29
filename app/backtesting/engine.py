"""Sequential Event-Driven Backtesting Simulation Engine."""

import logging
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from app.features.builder import FeatureBuilder
from app.agents.regime_agent import RegimeAgent
from app.agents.direction_agent import DirectionAgent
from app.agents.volatility_agent import VolatilityAgent
from app.agents.decision_agent import DecisionAgent
from app.intelligence.confidence import ConfidenceEngine
from app.intelligence.options_edge import OptionsEdgeAnalyzer
from app.backtesting.metrics import PerformanceMetrics, calculate_backtest_metrics

logger = logging.getLogger(__name__)


class TradeRecord(BaseModel):
    """Execution record for a simulated backtest trade."""
    entry_date: str
    exit_date: str
    action: str
    entry_price: float
    exit_price: float
    return_pct: float
    holding_days: int
    pnl: float


class BacktestResult(BaseModel):
    """Full backtest execution report."""
    symbol: str
    start_date: str
    end_date: str
    initial_capital: float
    final_capital: float
    metrics: PerformanceMetrics
    trades: List[TradeRecord]
    equity_curve: List[Dict[str, Any]]


class BacktestEngine:
    """Historical event-driven strategy simulation engine."""

    def __init__(
        self,
        initial_capital: float = 100_000.0,
        commission_pct: float = 0.0005,
        slippage_pct: float = 0.0005
    ):
        self.initial_capital = initial_capital
        self.commission_pct = commission_pct
        self.slippage_pct = slippage_pct

        self.regime_agent = RegimeAgent()
        self.direction_agent = DirectionAgent()
        self.volatility_agent = VolatilityAgent()

    def run(
        self,
        market_df: pd.DataFrame,
        symbol: str = "ASSET",
        context_df: Optional[pd.DataFrame] = None,
        warmup_bars: int = 50
    ) -> BacktestResult:
        """Execute chronological simulation without future look-ahead."""
        if len(market_df) <= warmup_bars:
            raise ValueError(f"Market data length ({len(market_df)}) must exceed warmup bars ({warmup_bars})")

        df = market_df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values("timestamp").reset_index(drop=True)

        # Precompute features historically
        features_df = FeatureBuilder.build_features(df, context_df=context_df)

        capital = self.initial_capital
        position = 0.0  # Units of stock held
        entry_price = 0.0
        entry_idx = 0
        trades: List[TradeRecord] = []
        trade_returns: List[float] = []

        equity_history = []

        for i in range(warmup_bars, len(df)):
            current_bar = df.iloc[i]
            current_price = float(current_bar["close"])
            date_str = str(current_bar["timestamp"])[:10]

            # Current features strictly up to bar i
            feat_row = features_df.iloc[i]

            # 1. Multi-Agent inference
            regime_out = self.regime_agent.analyze(feat_row)
            dir_out = self.direction_agent.analyze(feat_row, regime_label=regime_out.label)
            vol_out = self.volatility_agent.analyze(feat_row)
            
            # Options edge proxy
            edge_res = OptionsEdgeAnalyzer.calculate_edge(
                expected_volatility=vol_out.expected,
                current_price=current_price
            )

            # Confidence
            conf_out = ConfidenceEngine.calculate_confidence(
                direction_prob=dir_out.confidence,
                regime_conf=regime_out.confidence,
                volatility_conf=vol_out.confidence,
                regime_label=regime_out.label,
                direction_label=dir_out.prediction
            )

            # Decision
            decision = DecisionAgent.evaluate(
                regime_label=regime_out.label,
                regime_conf=regime_out.confidence,
                direction_label=dir_out.prediction,
                direction_prob=dir_out.confidence,
                probabilities=dir_out.probabilities,
                expected_volatility=vol_out.expected,
                volatility_edge=edge_res["volatility_edge"],
                calibrated_confidence=conf_out.confidence
            )

            # 2. Position Management & Execution
            if decision.action == "BUY" and position == 0.0:
                # Enter Long
                exec_price = current_price * (1.0 + self.slippage_pct)
                investable = capital * (1.0 - self.commission_pct)
                position = investable / exec_price
                capital = 0.0
                entry_price = exec_price
                entry_idx = i
            elif (decision.action in ("SELL", "NO_TRADE") or (i - entry_idx >= 15)) and position > 0.0:
                # Exit Long
                exec_price = current_price * (1.0 - self.slippage_pct)
                proceeds = (position * exec_price) * (1.0 - self.commission_pct)
                ret_pct = (exec_price / entry_price) - 1.0
                pnl = proceeds - (position * entry_price)

                trade = TradeRecord(
                    entry_date=str(df.iloc[entry_idx]["timestamp"])[:10],
                    exit_date=date_str,
                    action="LONG",
                    entry_price=round(entry_price, 2),
                    exit_price=round(exec_price, 2),
                    return_pct=round(ret_pct, 4),
                    holding_days=i - entry_idx,
                    pnl=round(pnl, 2)
                )
                trades.append(trade)
                trade_returns.append(ret_pct)

                capital = proceeds
                position = 0.0

            # Current Equity mark-to-market
            current_equity = capital + (position * current_price)
            equity_history.append({
                "date": date_str,
                "equity": round(current_equity, 2),
                "position": round(position, 4),
                "action": decision.action,
                "price": current_price
            })

        # Close open position on final bar
        if position > 0.0:
            final_price = float(df.iloc[-1]["close"]) * (1.0 - self.slippage_pct)
            proceeds = (position * final_price) * (1.0 - self.commission_pct)
            ret_pct = (final_price / entry_price) - 1.0
            pnl = proceeds - (position * entry_price)
            trades.append(TradeRecord(
                entry_date=str(df.iloc[entry_idx]["timestamp"])[:10],
                exit_date=str(df.iloc[-1]["timestamp"])[:10],
                action="LONG",
                entry_price=round(entry_price, 2),
                exit_price=round(final_price, 2),
                return_pct=round(ret_pct, 4),
                holding_days=len(df) - 1 - entry_idx,
                pnl=round(pnl, 2)
            ))
            trade_returns.append(ret_pct)
            capital = proceeds
            position = 0.0

        equity_series = pd.Series([e["equity"] for e in equity_history])
        benchmark_equity = df.iloc[warmup_bars:]["close"].reset_index(drop=True)

        metrics = calculate_backtest_metrics(
            equity_curve=equity_series,
            trade_returns=trade_returns,
            benchmark_equity=benchmark_equity
        )

        return BacktestResult(
            symbol=symbol,
            start_date=str(df.iloc[warmup_bars]["timestamp"])[:10],
            end_date=str(df.iloc[-1]["timestamp"])[:10],
            initial_capital=self.initial_capital,
            final_capital=round(equity_history[-1]["equity"] if equity_history else capital, 2),
            metrics=metrics,
            trades=trades,
            equity_curve=equity_history
        )
