from dataclasses import dataclass


@dataclass
class StrategyConfig:
    retrain_window: int = 250
    drift_patience: int = 5
    max_drawdown: float = 0.2
    vol_target: float = 0.01  # daily vol target for sizing
    transaction_cost_bps: float = 2.0


@dataclass
class BacktestConfig:
    initial_cash: float = 100_000.0
    slippage_bps: float = 1.0
