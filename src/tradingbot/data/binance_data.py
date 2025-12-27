from typing import Optional
import datetime as dt
import pandas as pd

try:
    import ccxt
except ImportError as e:
    raise ImportError("ccxt is required for Binance data. Install with `pip install ccxt`. ") from e


def load_binance_ohlcv(
    symbol: str = "BTC/USDT",
    timeframe: str = "1h",
    since: Optional[str] = None,
    limit: int = 1000,
) -> pd.DataFrame:
    """Load OHLCV from Binance via ccxt and return a DataFrame with `price` from close.

    Args:
        symbol: Trading pair like "BTC/USDT".
        timeframe: One of ccxt-supported intervals (e.g., "1m", "1h", "1d").
        since: ISO date string (UTC) to start from; if None, fetch recent.
        limit: Max number of bars to fetch.
    """
    exchange = ccxt.binance()
    params = {}

    since_ms = None
    if since:
        since_dt = pd.to_datetime(since)
        since_ms = int(since_dt.tz_localize("UTC").timestamp() * 1000)

    ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since_ms, limit=limit, params=params)
    if not ohlcv:
        raise ValueError("No OHLCV data returned from Binance.")

    # ohlcv: [timestamp_ms, open, high, low, close, volume]
    df = pd.DataFrame(ohlcv, columns=["time", "open", "high", "low", "close", "volume"])
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    df.set_index("time", inplace=True)
    out = df[["close", "high", "low"]].rename(columns={"close": "price"}).astype(float)
    out.index.name = "t"
    return out
