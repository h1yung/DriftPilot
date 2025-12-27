from dataclasses import dataclass

from river.drift import PageHinkley


@dataclass
class PageHinkleyDriftDetector:
    delta: float = 0.005
    threshold: float = 50.0
    min_instances: int = 30

    def __post_init__(self):
        self._ph = PageHinkley(delta=self.delta, threshold=self.threshold, min_instances=self.min_instances)

    def update(self, value: float) -> bool:
        """Update detector with a new numeric value (e.g., loss or error). Returns True if drift is detected."""
        self._ph.update(value)
        return bool(getattr(self._ph, "drift_detected", False))
