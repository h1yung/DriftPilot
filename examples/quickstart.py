import os
import sys

# Ensure src/tradingbot is on path for imports
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(CURRENT_DIR, "..", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))

from tradingbot.config import StrategyConfig, BacktestConfig
from tradingbot.data.crypto_data import load_btc_usd
from tradingbot.features.feature_engineering import compute_features
from tradingbot.models.predictor import SklearnLogisticPredictor
from tradingbot.drift.detectors import PageHinkleyDriftDetector
from tradingbot.risk.risk_manager import RiskManager
from tradingbot.execution.backtester import run_event_backtest
from tradingbot.utils.logging import setup_logging


def main() -> None:
    setup_logging()
    # Load BTC-USD data (daily)
    data = load_btc_usd(start="2020-01-01", end=None, interval="1d")

    strat_cfg = StrategyConfig(
        retrain_window=250,
        drift_patience=5,
        max_drawdown=0.2,
        vol_target=0.01,
        transaction_cost_bps=2.0,
    )
    bt_cfg = BacktestConfig(initial_cash=100_000.0, slippage_bps=1.0)

    model = SklearnLogisticPredictor(C=1.0, fit_intercept=True)
    drift = PageHinkleyDriftDetector(delta=0.01, threshold=30.0, min_instances=50)
    risk = RiskManager(max_drawdown=strat_cfg.max_drawdown, vol_target=strat_cfg.vol_target)

    result = run_event_backtest(
        df=data,
        feature_fn=compute_features,
        model=model,
        drift_detector=drift,
        risk_manager=risk,
        transaction_cost_bps=strat_cfg.transaction_cost_bps,
        retrain_window=strat_cfg.retrain_window,
        drift_patience=strat_cfg.drift_patience,
        initial_cash=bt_cfg.initial_cash,
    )

    print("Metrics:")
    for k, v in result.metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"Equity curve points: {len(result.equity_curve)}")


if __name__ == "__main__":
    main()
