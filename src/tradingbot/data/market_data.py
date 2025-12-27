from typing import Optional
import numpy as np
import pandas as pd


def generate_synthetic_prices(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic price series with regime shifts (trend vs mean-reversion)."""
    rng = np.random.default_rng(seed)
    prices = [100.0]
    regime = 0
    for t in range(1, n):
        if t % 500 == 0:
            regime = 1 - regime  # flip regime every 500 steps
        noise = rng.normal(0, 1)
        if regime == 0:
            # trending regime: small drift + noise
            drift = 0.05
            prices.append(prices[-1] * (1 + (drift + noise) / 100))
        else:
            # mean-reversion regime: revert to 100 with noise
            reversion = -0.1 * (prices[-1] - 100)
            prices.append(prices[-1] * (1 + (reversion + noise) / 100))
    df = pd.DataFrame({"price": prices})
    df.index.name = "t"
    return df
