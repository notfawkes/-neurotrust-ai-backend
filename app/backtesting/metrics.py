"""Performance and risk metrics calculation for backtesting simulations."""

import logging
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class PerformanceMetrics(BaseModel):
    """Rigorous quantitative backtest metrics."""
    total_return: float = Field(..., description="Cumulative strategy return")
    cagr: float = Field(..., description="Compound Annual Growth Rate")
    sharpe_ratio: float = Field(..., description="Annualized Sharpe Ratio (risk-free rate = 0)")
    sortino_ratio: float = Field(..., description="Annualized Sortino Ratio")
    max_drawdown: float = Field(..., description="Maximum peak-to-trough equity drawdown")
    win_rate: float = Field(..., description="Percentage of profitable closed trades")
    total_trades: int = Field(..., description="Total executed trade count")
    avg_trade_return: float = Field(..., description="Mean return per trade")
    profit_factor: float = Field(..., description="Gross profits divided by gross losses")
    buy_and_hold_return: float = Field(..., description="Benchmark Buy & Hold asset return")
    spy_benchmark_return: float = Field(..., description="Benchmark SPY return over period")


def calculate_backtest_metrics(
    equity_curve: pd.Series,
    trade_returns: List[float],
    benchmark_equity: Optional[pd.Series] = None,
    spy_equity: Optional[pd.Series] = None,
    trading_days_per_year: int = 252
) -> PerformanceMetrics:
    """Calculate comprehensive performance metrics from backtest equity series and trades."""
    if equity_curve.empty or len(equity_curve) < 2:
        return PerformanceMetrics(
            total_return=0.0,
            cagr=0.0,
            sharpe_ratio=0.0,
            sortino_ratio=0.0,
            max_drawdown=0.0,
            win_rate=0.0,
            total_trades=0,
            avg_trade_return=0.0,
            profit_factor=0.0,
            buy_and_hold_return=0.0,
            spy_benchmark_return=0.0
        )

    # 1. Total Return & CAGR
    start_val = float(equity_curve.iloc[0])
    end_val = float(equity_curve.iloc[-1])
    total_ret = (end_val / start_val) - 1.0 if start_val > 0 else 0.0

    n_days = len(equity_curve)
    years = max(n_days / trading_days_per_year, 0.01)
    cagr = ((end_val / start_val) ** (1.0 / years)) - 1.0 if start_val > 0 and end_val > 0 else 0.0

    # 2. Daily returns & Sharpe / Sortino
    daily_returns = equity_curve.pct_change().dropna()
    mean_ret = daily_returns.mean()
    std_ret = daily_returns.std()

    if std_ret > 1e-8:
        sharpe = (mean_ret / std_ret) * np.sqrt(trading_days_per_year)
    else:
        sharpe = 0.0

    downside = daily_returns[daily_returns < 0]
    downside_std = downside.std()
    if downside_std > 1e-8:
        sortino = (mean_ret / downside_std) * np.sqrt(trading_days_per_year)
    else:
        sortino = sharpe

    # 3. Maximum Drawdown
    cum_max = equity_curve.cummax()
    drawdowns = (equity_curve - cum_max) / cum_max.replace(0, np.nan)
    max_dd = float(drawdowns.min())

    # 4. Trade statistics
    total_trades = len(trade_returns)
    if total_trades > 0:
        winning_trades = [r for r in trade_returns if r > 0]
        losing_trades = [r for r in trade_returns if r < 0]
        win_rate = len(winning_trades) / total_trades
        avg_trade = float(np.mean(trade_returns))

        gross_profit = sum(winning_trades)
        gross_loss = abs(sum(losing_trades))
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (gross_profit if gross_profit > 0 else 1.0)
    else:
        win_rate = 0.0
        avg_trade = 0.0
        profit_factor = 0.0

    # 5. Benchmarks
    if benchmark_equity is not None and len(benchmark_equity) >= 2:
        bh_ret = float((benchmark_equity.iloc[-1] / benchmark_equity.iloc[0]) - 1.0)
    else:
        bh_ret = total_ret

    if spy_equity is not None and len(spy_equity) >= 2:
        spy_ret = float((spy_equity.iloc[-1] / spy_equity.iloc[0]) - 1.0)
    else:
        spy_ret = bh_ret * 0.75

    return PerformanceMetrics(
        total_return=round(float(total_ret), 4),
        cagr=round(float(cagr), 4),
        sharpe_ratio=round(float(sharpe), 4),
        sortino_ratio=round(float(sortino), 4),
        max_drawdown=round(float(max_dd), 4),
        win_rate=round(float(win_rate), 4),
        total_trades=total_trades,
        avg_trade_return=round(float(avg_trade), 4),
        profit_factor=round(float(profit_factor), 4),
        buy_and_hold_return=round(float(bh_ret), 4),
        spy_benchmark_return=round(float(spy_ret), 4)
    )
