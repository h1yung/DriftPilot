from dataclasses import dataclass

from ..config import StrategyConfig


@dataclass
class AdaptiveStrategy:
    config: StrategyConfig

    # Placeholder for future strategy-level coordination
    # Core loop is implemented in backtester for simplicity.
    pass
