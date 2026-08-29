"""Chronological Walk-Forward Validation without look-ahead leakage."""

import logging
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from app.features.builder import FeatureBuilder
from app.models.direction_model import DirectionModel
from app.agents.direction_agent import DirectionAgent
from app.backtesting.engine import BacktestEngine, BacktestResult

logger = logging.getLogger(__name__)


class SkippedWindowResult(BaseModel):
    """Details for a walk-forward window that was skipped due to training constraints."""
    window_idx: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    reason: str
    available_classes: List[str]


class WindowResult(BaseModel):
    """Out-of-sample metrics for a single walk-forward slice."""
    window_idx: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    train_samples: int
    test_samples: int
    test_return: float
    test_sharpe: float
    test_win_rate: float
    test_max_drawdown: float


class WalkForwardResult(BaseModel):
    """Aggregate walk-forward evaluation across sequential chronological splits."""
    symbol: str
    total_windows: int
    evaluated_windows: int
    skipped_windows: int
    num_windows: int = Field(description="Alias for evaluated_windows for backward compatibility")
    avg_out_of_sample_return: float
    avg_out_of_sample_sharpe: float
    avg_win_rate: float
    max_drawdown: float
    windows: List[WindowResult]
    skipped: List[SkippedWindowResult] = Field(default_factory=list)
    skip_reasons: List[str] = Field(default_factory=list)


class WalkForwardValidator:
    """Rigorous chronological walk-forward validation manager."""

    def __init__(
        self,
        train_window_size: int = 120,
        test_window_size: int = 40,
        step_size: int = 40
    ):
        self.train_window_size = train_window_size
        self.test_window_size = test_window_size
        self.step_size = step_size

    def evaluate(
        self,
        market_df: pd.DataFrame,
        symbol: str = "ASSET"
    ) -> WalkForwardResult:
        """Run rolling train -> out-of-sample test validation."""
        df = market_df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values("timestamp").reset_index(drop=True)

        n_bars = len(df)
        min_required = self.train_window_size + self.test_window_size
        if n_bars < min_required:
            raise ValueError(f"Data length ({n_bars}) too short for train ({self.train_window_size}) + test ({self.test_window_size})")

        windows: List[WindowResult] = []
        skipped: List[SkippedWindowResult] = []
        skip_reasons: List[str] = []

        window_idx = 0
        start_idx = 0

        while (start_idx + self.train_window_size + self.test_window_size) <= n_bars:
            train_end_idx = start_idx + self.train_window_size
            test_end_idx = train_end_idx + self.test_window_size

            train_df = df.iloc[start_idx:train_end_idx].reset_index(drop=True)
            test_df = df.iloc[train_end_idx:test_end_idx].reset_index(drop=True)

            train_start_str = str(train_df.iloc[0]["timestamp"])[:10]
            train_end_str = str(train_df.iloc[-1]["timestamp"])[:10]
            test_start_str = str(test_df.iloc[0]["timestamp"])[:10]
            test_end_str = str(test_df.iloc[-1]["timestamp"])[:10]

            # Build features & labels for train window
            train_feats = FeatureBuilder.build_features(train_df)
            y_train_dir, _ = FeatureBuilder.generate_direction_labels(train_df)

            # Check unique classes for direction classifier
            valid_mask = ~y_train_dir.isna()
            y_train_valid = y_train_dir[valid_mask]
            unique_classes = sorted([str(c) for c in y_train_valid.unique()])

            # Validate minimum 2 classes for classification training
            if len(unique_classes) < 2:
                skip_msg = (
                    f"Insufficient classes for direction model training: "
                    f"{unique_classes} (minimum 2 classes required, got {len(unique_classes)})"
                )
                logger.warning(
                    "Skipping walk-forward window %d (%s..%s -> %s..%s): %s",
                    window_idx, train_start_str, train_end_str, test_start_str, test_end_str, skip_msg
                )
                skipped.append(SkippedWindowResult(
                    window_idx=window_idx,
                    train_start=train_start_str,
                    train_end=train_end_str,
                    test_start=test_start_str,
                    test_end=test_end_str,
                    reason=skip_msg,
                    available_classes=unique_classes
                ))
                skip_reasons.append(skip_msg)
                start_idx += self.step_size
                window_idx += 1
                continue

            # Fit directional model on train split
            dir_model = DirectionModel()
            dir_model.fit(train_feats.loc[valid_mask], y_train_valid)

            # Run out-of-sample test simulation with window-trained direction model
            combined_test_df = df.iloc[max(0, train_end_idx - 30):test_end_idx].reset_index(drop=True)
            engine = BacktestEngine()
            engine.direction_agent = DirectionAgent(model=dir_model)
            test_res = engine.run(combined_test_df, symbol=symbol, warmup_bars=min(25, len(combined_test_df) - 5))

            m = test_res.metrics
            w_res = WindowResult(
                window_idx=window_idx,
                train_start=train_start_str,
                train_end=train_end_str,
                test_start=test_start_str,
                test_end=test_end_str,
                train_samples=len(train_df),
                test_samples=len(test_df),
                test_return=m.total_return,
                test_sharpe=m.sharpe_ratio,
                test_win_rate=m.win_rate,
                test_max_drawdown=m.max_drawdown
            )
            windows.append(w_res)

            start_idx += self.step_size
            window_idx += 1

        total_windows = len(windows) + len(skipped)
        evaluated_windows = len(windows)
        skipped_windows = len(skipped)

        avg_ret = float(np.mean([w.test_return for w in windows])) if windows else 0.0
        avg_sharpe = float(np.mean([w.test_sharpe for w in windows])) if windows else 0.0
        avg_win_rate = float(np.mean([w.test_win_rate for w in windows])) if windows else 0.0
        max_dd = float(min([w.test_max_drawdown for w in windows])) if windows else 0.0

        return WalkForwardResult(
            symbol=symbol,
            total_windows=total_windows,
            evaluated_windows=evaluated_windows,
            skipped_windows=skipped_windows,
            num_windows=evaluated_windows,
            avg_out_of_sample_return=round(avg_ret, 4),
            avg_out_of_sample_sharpe=round(avg_sharpe, 4),
            avg_win_rate=round(avg_win_rate, 4),
            max_drawdown=round(max_dd, 4),
            windows=windows,
            skipped=skipped,
            skip_reasons=skip_reasons
        )
