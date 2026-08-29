"""Script to run historical strategy backtests and walk-forward evaluations."""

import argparse
import logging
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.config import settings
from app.data.pipeline import DataPipeline
from app.backtesting.engine import BacktestEngine
from app.backtesting.walk_forward import WalkForwardValidator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_backtest")


def main():
    parser = argparse.ArgumentParser(description="Run backtest simulation or walk-forward validation.")
    parser.add_argument("--symbol", type=str, default="NVDA", help="Ticker symbol to backtest")
    parser.add_argument("--capital", type=float, default=100_000.0, help="Initial portfolio capital")
    parser.add_argument("--walk-forward", action="store_true", help="Execute rolling walk-forward validation")
    args = parser.parse_args()

    sym = args.symbol.strip().upper()
    pipeline = DataPipeline()
    market_df = pipeline.load_normalized_market(sym)

    if args.walk_forward:
        logger.info("Executing Chronological Walk-Forward Validation for %s (%d bars)...", sym, len(market_df))
        validator = WalkForwardValidator(train_window_size=120, test_window_size=40, step_size=40)
        res = validator.evaluate(market_df, symbol=sym)

        print("\n=======================================================")
        print(f"       WALK-FORWARD VALIDATION SUMMARY: {sym}")
        print("=======================================================")
        print(f"Total Windows Attempted:      {res.total_windows}")
        print(f"Total Windows Evaluated:      {res.evaluated_windows}")
        print(f"Total Windows Skipped:        {res.skipped_windows}")
        print(f"Avg Out-of-Sample Return:     {res.avg_out_of_sample_return*100:+.2f}%")
        print(f"Avg Out-of-Sample Sharpe:     {res.avg_out_of_sample_sharpe:.2f}")
        print(f"Avg Out-of-Sample Win Rate:   {res.avg_win_rate*100:.1f}%")
        print(f"Worst Case Max Drawdown:      {res.max_drawdown*100:.2f}%")
        print("-------------------------------------------------------")
        for w in res.windows:
            print(f"Window {w.window_idx:02d} [EVALUATED] | Train: {w.train_start}..{w.train_end} | Test: {w.test_start}..{w.test_end} | Ret: {w.test_return*100:+.2f}% | Sharpe: {w.test_sharpe:.2f}")
        for s in res.skipped:
            print(f"Window {s.window_idx:02d} [SKIPPED]   | Train: {s.train_start}..{s.train_end} | Test: {s.test_start}..{s.test_end} | Reason: {s.reason}")
        print("=======================================================\n")
    else:
        logger.info("Running Sequential Event-Driven Backtest for %s (%d bars)...", sym, len(market_df))
        engine = BacktestEngine(initial_capital=args.capital)
        res = engine.run(market_df, symbol=sym)
        m = res.metrics

        print("\n=======================================================")
        print(f"          STRATEGY BACKTEST RESULTS: {sym}")
        print("=======================================================")
        print(f"Period:               {res.start_date} to {res.end_date}")
        print(f"Initial Capital:      ${res.initial_capital:,.2f}")
        print(f"Final Capital:        ${res.final_capital:,.2f}")
        print(f"Total Strategy Return:{m.total_return*100:+.2f}%")
        print(f"CAGR:                 {m.cagr*100:+.2f}%")
        print(f"Sharpe Ratio:         {m.sharpe_ratio:.2f}")
        print(f"Sortino Ratio:        {m.sortino_ratio:.2f}")
        print(f"Max Drawdown:         {m.max_drawdown*100:.2f}%")
        print(f"Win Rate:             {m.win_rate*100:.1f}%")
        print(f"Total Trades:         {m.total_trades}")
        print(f"Profit Factor:        {m.profit_factor:.2f}")
        print(f"Avg Return / Trade:   {m.avg_trade_return*100:+.2f}%")
        print("-------------------------------------------------------")
        print(f"Benchmark Buy & Hold: {m.buy_and_hold_return*100:+.2f}%")
        print(f"Benchmark SPY Return: {m.spy_benchmark_return*100:+.2f}%")
        print("=======================================================\n")


if __name__ == "__main__":
    main()
