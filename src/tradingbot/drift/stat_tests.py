from typing import Dict, Tuple
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def ks_feature_drift(X: pd.DataFrame, baseline_window: int = 500, recent_window: int = 250, alpha: float = 0.05) -> pd.DataFrame:
    """Compute KS test per feature comparing baseline vs recent windows.

    Returns a DataFrame with columns: feature, stat, pvalue, drift (p < alpha).
    """
    if len(X) < baseline_window + recent_window:
        raise ValueError("Not enough samples for KS test windows.")
    baseline = X.iloc[-(baseline_window + recent_window) : -recent_window]
    recent = X.iloc[-recent_window:]
    rows = []
    for col in X.columns:
        a = baseline[col].dropna().values
        b = recent[col].dropna().values
        if len(a) < 10 or len(b) < 10:
            rows.append({"feature": col, "stat": np.nan, "pvalue": np.nan, "drift": False})
            continue
        stat, p = ks_2samp(a, b)
        rows.append({"feature": col, "stat": float(stat), "pvalue": float(p), "drift": bool(p < alpha)})
    return pd.DataFrame(rows)


def population_stability_index(a: np.ndarray, b: np.ndarray, bins: int = 10) -> float:
    """Compute PSI between two samples by quantile binning on `a`.
    Lower PSI indicates stability; >0.25 often considered large drift.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    # Define bins using a's quantiles
    quantiles = np.linspace(0, 1, bins + 1)
    cuts = np.quantile(a[~np.isnan(a)], quantiles)
    # Avoid duplicates
    cuts = np.unique(cuts)
    if len(cuts) < 2:
        return 0.0
    a_hist, _ = np.histogram(a[~np.isnan(a)], bins=cuts)
    b_hist, _ = np.histogram(b[~np.isnan(b)], bins=cuts)
    a_pct = a_hist / max(1, a_hist.sum())
    b_pct = b_hist / max(1, b_hist.sum())
    psi = np.sum((a_pct - b_pct) * np.log((a_pct + 1e-12) / (b_pct + 1e-12)))
    return float(abs(psi))


def psi_feature_drift(X: pd.DataFrame, baseline_window: int = 500, recent_window: int = 250) -> pd.DataFrame:
    """Compute PSI per feature between baseline and recent windows.

    Returns DataFrame with columns: feature, psi.
    """
    if len(X) < baseline_window + recent_window:
        raise ValueError("Not enough samples for PSI windows.")
    baseline = X.iloc[-(baseline_window + recent_window) : -recent_window]
    recent = X.iloc[-recent_window:]
    rows = []
    for col in X.columns:
        psi = population_stability_index(baseline[col].values, recent[col].values)
        rows.append({"feature": col, "psi": psi})
    return pd.DataFrame(rows)
