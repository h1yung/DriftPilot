from dataclasses import dataclass
from typing import Callable, Dict, Tuple, Optional
import numpy as np
import pandas as pd

from ..metrics.evaluation import sharpe_ratio, max_drawdown


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    metrics: Dict[str, float]


def run_event_backtest(
    df: pd.DataFrame,
    feature_fn: Callable[[pd.DataFrame], Tuple[pd.DataFrame, pd.Series]],
    model,
    drift_detector,
    risk_manager,
    transaction_cost_bps: float = 2.0,
    retrain_window: int = 250,
    drift_patience: int = 5,
    initial_cash: float = 100_000.0,
    signal_fn: Optional[Callable[[int, pd.DataFrame, pd.DataFrame], float]] = None,
    rebalance_every: int = 5,
    rebalance_mode: Optional[str] = None,  # 'weekly_friday' | 'monthly_eom' | None
    atr_stop_multiple: Optional[float] = None,
    use_trailing_stop: bool = False,
) -> BacktestResult:
    X, y = feature_fn(df)
    X_np = X.values
    y_np = y.fillna(0).values

    # initial train on first window when using model-based strategy
    start = retrain_window
    if model is not None:
        model.fit(X_np[:start], y_np[:start])

    equity = initial_cash
    peak = equity
    pos = 0.0  # fraction of capital in asset
    equity_curve = []
    drift_wait = 0
    last_rebalance_t = start

    returns = df["price"].pct_change().fillna(0.0)
    if isinstance(returns, pd.DataFrame):
        returns = returns.iloc[:, 0]

    # Precompute calendar markers
    idx = df.index
    is_month_end = getattr(idx, "is_month_end", np.array([False] * len(idx)))
    dayofweek = getattr(idx, "dayofweek", np.array([0] * len(idx)))

    entry_price: Optional[float] = None
    stop_price: Optional[float] = None

    for t in range(start, len(df) - 1):
        # Decide target position
        if signal_fn is not None:
            # Rule-based long-term signal, rebalance only on schedule
            do_rebalance = False
            if rebalance_mode == "weekly_friday":
                do_rebalance = dayofweek[t] == 4 and t > last_rebalance_t
            elif rebalance_mode == "monthly_eom":
                do_rebalance = bool(is_month_end[t]) and t > last_rebalance_t
            else:
                do_rebalance = (t - last_rebalance_t) >= rebalance_every

            if do_rebalance:
                target_pos = float(signal_fn(t, df, X))
                last_rebalance_t = t
            else:
                target_pos = pos
            # use longer-term vol if available, else fallback
            vol_feature = "vol_60" if "vol_60" in X.columns else "vol_20"
            vol = max(1e-6, float(X[vol_feature].iloc[t]))
            size = risk_manager.position_size(vol)
            # scale target pos by size
            target_pos = max(0.0, min(1.0, target_pos * size))

            # ATR-based stop loss and trailing
            if atr_stop_multiple and "atr_14" in X.columns:
                atr = float(X["atr_14"].iloc[t])
                price_t = float(df["price"].iloc[t])
                # set/refresh stop on new entries
                if pos == 0.0 and target_pos != 0.0:
                    entry_price = price_t
                    if target_pos > 0:
                        stop_price = entry_price - atr_stop_multiple * atr
                    else:
                        stop_price = entry_price + atr_stop_multiple * atr
                # update trailing stop
                if use_trailing_stop and stop_price is not None:
                    if pos > 0:
                        stop_price = max(stop_price, price_t - atr_stop_multiple * atr)
                    elif pos < 0:
                        stop_price = min(stop_price, price_t + atr_stop_multiple * atr)
                # enforce stop exit
                if stop_price is not None:
                    if pos > 0 and price_t <= stop_price:
                        target_pos = 0.0
                        entry_price = None
                        stop_price = None
                    elif pos < 0 and price_t >= stop_price:
                        target_pos = 0.0
                        entry_price = None
                        stop_price = None
        else:
            # Predict probability of up move next step
            p_up = float(model.predict_proba(X_np[t : t + 1])[0])
            vol = max(1e-6, float(X["vol_20"].iloc[t]))
            size = risk_manager.position_size(vol)
            target_pos = size if p_up > 0.5 else 0.0
        # size already computed in branch; target_pos set accordingly
        # transaction cost on change in position
        pos_change = target_pos - pos
        cost = abs(pos_change) * transaction_cost_bps / 10_000

        # apply return
        r = returns.iloc[t + 1]
        equity = equity * (1 + pos * r - cost)
        peak = max(peak, equity)

        # performance-based drift signal (e.g., error spike simulated via 1 - p_up when wrong)
        if signal_fn is None and model is not None:
            pred = 1 if p_up > 0.5 else 0
            err = abs(pred - y_np[t])
            drift = drift_detector.update(float(err))
            if drift:
                drift_wait += 1
            if drift_wait >= drift_patience:
                # retrain on recent window
                start_t = max(0, t - retrain_window)
                model.fit(X_np[start_t:t], y_np[start_t:t])
                drift_wait = 0

        # risk-off if drawdown too large
        if risk_manager.risk_off(peak, equity):
            pos = 0.0
        else:
            pos = target_pos

        equity_curve.append(equity)

    eq_series = pd.Series(equity_curve, index=df.index[retrain_window : len(df) - 1])
    metrics = {
        "sharpe": sharpe_ratio(eq_series.pct_change().fillna(0.0)),
        "max_drawdown": max_drawdown(eq_series),
        "final_equity": float(eq_series.iloc[-1]) if len(eq_series) else float(initial_cash),
    }
    return BacktestResult(equity_curve=eq_series, metrics=metrics)
