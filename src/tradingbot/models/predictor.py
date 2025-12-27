from dataclasses import dataclass
from typing import Optional
import numpy as np

from sklearn.linear_model import LogisticRegression


@dataclass
class SklearnLogisticPredictor:
    C: float = 1.0
    fit_intercept: bool = True
    model: Optional[LogisticRegression] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model = LogisticRegression(C=self.C, fit_intercept=self.fit_intercept, max_iter=1000)
        self.model.fit(X, y)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fitted.")
        proba = self.model.predict_proba(X)
        return proba[:, 1]
