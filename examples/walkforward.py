import os
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(CURRENT_DIR, "..", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))

from tradingbot.data.crypto_data import load_btc_usd
from tradingbot.features.feature_engineering import compute_features
from tradingbot.models.predictor import SklearnLogisticPredictor
from tradingbot.drift.detectors import PageHinkleyDriftDetector
from tradingbot.risk.risk_manager import RiskManager
from tradingbot.evaluation.walk_forward import walk_forward_backtest


def main() -> None:
    df = load_btc_usd(start="2022-01-01", end=None, interval="1d")
    risk = RiskManager(max_drawdown=0.25, vol_target=0.01)

    def model_factory():
        return SklearnLogisticPredictor(C=1.0, fit_intercept=True)

    def drift_factory():
        return PageHinkleyDriftDetector(delta=0.01, threshold=30.0, min_instances=50)

    folds = walk_forward_backtest(
        df=df,
        feature_fn=compute_features,
        model_factory=model_factory,
        risk_manager=risk,
        drift_detector_factory=drift_factory,
        train_window=500,
        test_window=250,
        step=250,
        transaction_cost_bps=2.0,
    )
    print(folds)


if __name__ == "__main__":
    main()
