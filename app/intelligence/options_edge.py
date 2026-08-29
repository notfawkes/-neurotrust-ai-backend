"""Options Implied vs Realized Volatility Edge Analyzer."""

import logging
from typing import Dict, List, Optional
import numpy as np
from app.data.models.options import OptionsData

logger = logging.getLogger(__name__)


class OptionsEdgeAnalyzer:
    """Computes volatility edge between predicted future realized volatility and implied market volatility."""

    @staticmethod
    def extract_composite_iv(
        options_data: List[OptionsData],
        current_price: Optional[float] = None
    ) -> float:
        """Extract representative ATM/near-term implied volatility from options chain."""
        if not options_data:
            return 0.25  # Standard baseline IV

        valid_ivs = []
        weights = []

        for contract in options_data:
            if contract.implied_volatility is not None and 0.01 < contract.implied_volatility < 3.0:
                iv = contract.implied_volatility
                # Weight closer to ATM higher if current_price provided
                weight = 1.0
                if current_price and current_price > 0:
                    distance = abs(contract.strike - current_price) / current_price
                    weight = np.exp(-5.0 * distance)
                
                valid_ivs.append(iv)
                weights.append(weight)

        if not valid_ivs:
            return 0.25

        if sum(weights) > 0:
            composite_iv = float(np.average(valid_ivs, weights=weights))
        else:
            composite_iv = float(np.mean(valid_ivs))

        return round(max(0.05, min(2.0, composite_iv)), 4)

    @classmethod
    def calculate_edge(
        cls,
        expected_volatility: float,
        options_data: Optional[List[OptionsData]] = None,
        current_price: Optional[float] = None,
        explicit_iv: Optional[float] = None
    ) -> Dict[str, float]:
        """Compute the volatility edge: expected_volatility - implied_volatility."""
        if explicit_iv is not None and explicit_iv > 0:
            iv = round(explicit_iv, 4)
        elif options_data:
            iv = cls.extract_composite_iv(options_data, current_price)
        else:
            # Fallback IV estimate based on expected volatility with slight discount/premium
            iv = round(max(0.05, expected_volatility * 0.95), 4)

        edge = round(expected_volatility - iv, 4)

        return {
            "expected_volatility": round(expected_volatility, 4),
            "implied_volatility": iv,
            "volatility_edge": edge
        }
