import os
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(CURRENT_DIR, "..", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))

from tradingbot.data.crypto_data import load_btc_usd
from tradingbot.features.feature_engineering import compute_features_long_term
from tradingbot.strategy.long_term import LongTermSignal
from tradingbot.risk.risk_manager import RiskManager
from tradingbot.execution.backtester import run_event_backtest
from tradingbot.utils.logging import setup_logging


def main() -> None:
    setup_logging()
    # Daily BTC data
    df = load_btc_usd(start="2018-01-01", end=None, interval="1d")

    # Long-term signal (SMA 50>200 & positive 60-day momentum)
    signal = LongTermSignal(
        sma_short=50,
        sma_long=200,
        momentum_window=60,
        momentum_threshold=0.0,
        allow_short=True,
        neutral_band_pct=0.01,
    )
    risk = RiskManager(max_drawdown=0.3, vol_target=0.01)

    result = run_event_backtest(
        df=df,
        feature_fn=compute_features_long_term,
        model=None,
        drift_detector=None,
        risk_manager=risk,
        transaction_cost_bps=2.0,
        retrain_window=750,  # not used in rule-based
        drift_patience=10,   # not used in rule-based
        initial_cash=100_000.0,
        signal_fn=signal.target_position,
        rebalance_every=5,
        rebalance_mode="weekly_friday",
        atr_stop_multiple=2.0,
        use_trailing_stop=True,
    )

    print("Metrics (long-term):")
    for k, v in result.metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"Equity curve points: {len(result.equity_curve)}")


if __name__ == "__main__":
    main()
