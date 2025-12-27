from dataclasses import dataclass
import pandas as pd


@dataclass
class LongTermSignal:
    sma_short: int = 50
    sma_long: int = 200
    momentum_window: int = 60
    momentum_threshold: float = 0.0  # require positive momentum
    allow_short: bool = True
    neutral_band_pct: float = 0.01  # 1% band around SMA crossover to avoid whipsaws

    def target_position(self, t: int, df: pd.DataFrame, X: pd.DataFrame) -> float:
        """Return target position fraction [0,1] based on SMA crossover and momentum filter.

        Uses features from `compute_features_long_term`. If data insufficient, return 0.
        """
        if t < max(self.sma_long, self.momentum_window):
            return 0.0
        sma_s = float(X["sma_50"].iloc[t])
        sma_l = float(X["sma_200"].iloc[t])
        mom = float(X["mom_60"].iloc[t])
        if sma_l == 0:
            return 0.0
        band = abs((sma_s - sma_l) / sma_l)
        if band < self.neutral_band_pct:
            return 0.0
        if sma_s > sma_l and mom > self.momentum_threshold:
            return 1.0
        if self.allow_short and sma_s < sma_l and mom < -self.momentum_threshold:
            return -1.0
        return 0.0
