from dataclasses import dataclass


@dataclass
class RiskManager:
    max_drawdown: float = 0.2
    vol_target: float = 0.01

    def position_size(self, vol_estimate: float) -> float:
        if vol_estimate <= 0:
            return 0.0
        size = self.vol_target / vol_estimate
        return max(0.0, min(1.0, size))

    def risk_off(self, peak_equity: float, equity: float) -> bool:
        if peak_equity <= 0:
            return False
        dd = 1 - (equity / peak_equity)
        return dd >= self.max_drawdown
