from dataclasses import dataclass
from typing import Callable, Tuple, Dict, List
import numpy as np
import pandas as pd

from ..metrics.evaluation import sharpe_ratio, max_drawdown


@dataclass
class FoldResult:
    start: int
    end: int
    sharpe: float
    mdd: float
    final_equity: float


def walk_forward_backtest(
    df: pd.DataFrame,
    feature_fn: Callable[[pd.DataFrame], Tuple[pd.DataFrame, pd.Series]],
    model_factory: Callable[[], object],
    risk_manager,
    drift_detector_factory: Callable[[], object],
    train_window: int = 500,
    test_window: int = 250,
    step: int = 250,
    transaction_cost_bps: float = 2.0,
) -> pd.DataFrame:
    """Run walk-forward over df, training on each window and testing on next window.

    Returns a DataFrame of per-fold metrics.
    """
    from ..execution.backtester import run_event_backtest

    X, y = feature_fn(df)
    n = len(df)
    folds: List[FoldResult] = []

    for start in range(train_window, n - test_window, step):
        # Slice data for this fold
        df_fold = df.iloc[: start + test_window]
        model = model_factory()
        drift = drift_detector_factory()
        res = run_event_backtest(
            df=df_fold,
            feature_fn=feature_fn,
            model=model,
            drift_detector=drift,
            risk_manager=risk_manager,
            transaction_cost_bps=transaction_cost_bps,
            retrain_window=train_window,
            drift_patience=5,
            initial_cash=100_000.0,
        )
        eq = res.equity_curve
        # Evaluate only the test segment (last test_window)
        test_eq = eq.iloc[-test_window:] if len(eq) >= test_window else eq
        sr = sharpe_ratio(test_eq.pct_change().fillna(0.0))
        mdd = max_drawdown(test_eq)
        final_eq = float(test_eq.iloc[-1]) if len(test_eq) else float(100_000.0)
        folds.append(FoldResult(start=start, end=start + test_window, sharpe=sr, mdd=mdd, final_equity=final_eq))

    return pd.DataFrame([f.__dict__ for f in folds])
