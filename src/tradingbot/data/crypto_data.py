from typing import Optional
import pandas as pd

try:
    import yfinance as yf
except ImportError as e:
    raise ImportError("yfinance is required for crypto data loading. Install with `pip install yfinance`. ") from e


def load_btc_usd(start: Optional[str] = None, end: Optional[str] = None, interval: str = "1d") -> pd.DataFrame:
    """Load BTC-USD OHLCV data and return a DataFrame with columns: `price` (Close), `high`, `low`.

    Args:
        start: e.g., "2020-01-01"
        end: e.g., "2025-12-01"
        interval: e.g., "1d", "1h"
    """
    df = yf.download("BTC-USD", start=start, end=end, interval=interval, progress=False)
    if df.empty:
        raise ValueError("No BTC-USD data returned. Check date range or internet connectivity.")
    out = df[["Close", "High", "Low"]].rename(columns={"Close": "price", "High": "high", "Low": "low"}).astype(float)
    out.index.name = "t"
    return out
