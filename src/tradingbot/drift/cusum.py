from dataclasses import dataclass
import numpy as np


@dataclass
class CUSUMDetector:
    threshold: float = 5.0
    drift: bool = False

    def __post_init__(self):
        self._pos = 0.0
        self._neg = 0.0

    def update(self, x: float) -> bool:
        """Update with a centered observation x; set drift if sums exceed threshold."""
        self._pos = max(0.0, self._pos + x)
        self._neg = min(0.0, self._neg + x)
        if self._pos > self.threshold or abs(self._neg) > self.threshold:
            self.drift = True
        return self.drift

    def reset(self):
        self._pos = 0.0
        self._neg = 0.0
        self.drift = False
