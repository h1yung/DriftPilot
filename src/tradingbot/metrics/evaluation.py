import numpy as np
import pandas as pd


def sharpe_ratio(returns: pd.Series, risk_free: float = 0.0) -> float:
    excess = returns - risk_free / 252
    mu = excess.mean()
    sigma = excess.std()
    if sigma == 0:
        return 0.0
    return float(np.sqrt(252) * mu / sigma)


def max_drawdown(equity: pd.Series) -> float:
    cummax = equity.cummax()
    dd = (equity / cummax) - 1.0
    return float(-dd.min() if len(dd) else 0.0)
