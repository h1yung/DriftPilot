import pandas as pd


def compute_features(df: pd.DataFrame, price_col: str = "price") -> pd.DataFrame:
    px = df[price_col]
    # Ensure series, not a single-column DataFrame
    if isinstance(px, pd.DataFrame):
        px = px.iloc[:, 0]
    ret = px.pct_change().fillna(0.0)
    vol = ret.rolling(20).std().bfill().fillna(0.0)
    mom = px.pct_change(10).fillna(0.0)
    rsi = _rsi(px, window=14)
    X = pd.DataFrame({
        "ret_1": ret,
        "vol_20": vol,
        "mom_10": mom,
        "rsi_14": rsi,
    }, index=df.index)
    y = (ret.shift(-1) > 0).astype(int)
    return X, y


def _rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    roll_up = up.rolling(window).mean()
    roll_down = down.rolling(window).mean()
    rs = roll_up / (roll_down + 1e-8)
    rsi = 100 - (100 / (1 + rs))
    return rsi.bfill().fillna(50)


def compute_features_long_term(df: pd.DataFrame, price_col: str = "price") -> pd.DataFrame:
    """Longer-term daily features: SMA(50/200), momentum 60/120, volatility 60, ATR(14).

    Returns (X, y) with slower features aiming at trend detection and risk sizing.
    """
    px = df[price_col]
    if isinstance(px, pd.DataFrame):
        px = px.iloc[:, 0]
    ret = px.pct_change().fillna(0.0)
    vol_60 = ret.rolling(60).std().bfill().fillna(0.0)
    mom_60 = px.pct_change(60).fillna(0.0)
    mom_120 = px.pct_change(120).fillna(0.0)
    sma_50 = px.rolling(50).mean().bfill()
    sma_200 = px.rolling(200).mean().bfill()

    # ATR(14) using high/low and previous close if available
    if {"high", "low"}.issubset(df.columns):
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        prev_close = px.shift(1)
        tr = pd.concat([
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ], axis=1).max(axis=1)
        atr_14 = tr.rolling(14).mean().bfill().fillna(0.0)
    else:
        atr_14 = (ret.rolling(14).std() * px).bfill().fillna(0.0)

    X = pd.DataFrame({
        "vol_60": vol_60,
        "mom_60": mom_60,
        "mom_120": mom_120,
        "sma_50": sma_50,
        "sma_200": sma_200,
        "atr_14": atr_14,
    }, index=df.index)
    y = (ret.shift(-1) > 0).astype(int)
    return X, y
