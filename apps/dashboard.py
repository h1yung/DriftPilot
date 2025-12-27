import os
import sys
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(CURRENT_DIR, "..", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))

from tradingbot.data.crypto_data import load_btc_usd
from tradingbot.data.binance_data import load_binance_ohlcv
from tradingbot.features.feature_engineering import compute_features
from tradingbot.models.predictor import SklearnLogisticPredictor
from tradingbot.drift.detectors import PageHinkleyDriftDetector
from tradingbot.drift.stat_tests import ks_feature_drift, psi_feature_drift
from tradingbot.risk.risk_manager import RiskManager
from tradingbot.execution.backtester import run_event_backtest
from tradingbot.config import StrategyConfig, BacktestConfig

st.set_page_config(page_title="Adaptive Quant BTC Dashboard", layout="wide")

st.title("Adaptive Quant Trading — BTC-USD")

with st.sidebar:
    st.header("Parameters")
    strategy = st.selectbox("Strategy", ["Adaptive Logistic", "Long-Term SMA Momentum"], index=1)
    data_source = st.selectbox("Data Source", ["Yahoo BTC-USD", "Binance BTC/USDT"], index=0)
    start = st.date_input("Start", pd.to_datetime("2020-01-01"))
    end = st.date_input("End", pd.Timestamp.today())
    interval = st.selectbox("Interval", ["1d", "1h"], index=0)
    if strategy == "Adaptive Logistic":
        retrain_window = st.slider("Retrain Window", 50, 500, 250, step=25)
        drift_delta = st.number_input("Drift Delta", value=0.01, step=0.005)
        drift_threshold = st.number_input("Drift Threshold", value=30.0, step=5.0)
        drift_min_instances = st.number_input("Drift Min Instances", value=50, step=5)
        drift_patience = st.slider("Drift Patience", 1, 20, 5)
    else:
        sma_short = st.slider("SMA Short", 20, 100, 50, step=5)
        sma_long = st.slider("SMA Long", 100, 300, 200, step=10)
        momentum_threshold = st.number_input("Momentum Threshold (60d)", value=0.0, step=0.01, format="%0.2f")
        allow_short = st.checkbox("Allow Short", value=True)
        neutral_band_pct = st.number_input("Neutral Band (%)", value=1.0, step=0.5, format="%0.1f") / 100.0
        rebalance_mode = st.selectbox("Rebalance Mode", ["Every N Days", "Weekly (Friday)", "Monthly (Month-End)"], index=0)
        if rebalance_mode == "Every N Days":
            rebalance_every = st.slider("Rebalance Every (days)", 1, 20, 5)
        else:
            rebalance_every = 5
        atr_stop_multiple = st.number_input("ATR Stop Multiple", value=2.0, step=0.5)
        use_trailing_stop = st.checkbox("Use Trailing Stop", value=True)
    vol_target = st.number_input("Vol Target", value=0.01, step=0.005, format="%0.4f")
    max_dd = st.number_input("Max Drawdown", value=0.2, step=0.05, format="%0.2f")
    tx_cost_bps = st.number_input("Tx Cost (bps)", value=2.0, step=0.5)
    initial_cash = st.number_input("Initial Cash", value=100_000.0, step=10_000.0)

    with st.expander("About — Parameters & Charts"):
        st.markdown(
            """
            Strategy:
            - Adaptive Logistic: Short-term, model-based. Learns a directional classifier and adapts via drift detection.
            - Long-Term SMA Momentum: Rule-based daily trend/mean-reversion using SMA(50/200), momentum, optional shorting.

            Data & Cadence:
            - Data Source: Yahoo (BTC-USD) or Binance (BTC/USDT). Yahoo supports daily/hourly; Binance supports 1h/1d.
            - Interval: Bar timeframe (choose "1d" for long-term). Higher freq increases noise and costs.

            Adaptive Parameters:
            - Retrain Window: Bars used for refit after persistent drift.
            - Drift Delta / Threshold / Min Instances: Page-Hinkley sensitivity. Higher threshold = less sensitive.
            - Drift Patience: Consecutive drift detections before retraining.

            Long-Term Parameters:
            - SMA Short / SMA Long: Moving averages for crossover (default 50/200 days).
            - Momentum Threshold (60d): Require positive momentum for longs; negative for shorts.
            - Allow Short: Enable short exposure when trend is down and momentum is negative.
            - Neutral Band (%): Flat zone around SMA crossover to avoid whipsaws (e.g., 1–2%).
            - Rebalance Mode: Align changes to Weekly (Friday), Monthly (Month-End), or Every N Days.
            - Rebalance Every (days): Used only when mode is Every N Days.
            - ATR Stop Multiple: Stop distance in ATR units (e.g., 2x ATR). Optional trailing updates with price.
            - Use Trailing Stop: Trail stop as price moves favorably; helps lock gains.

            Risk & Costs:
            - Vol Target: Volatility-scaling for position size. Higher target = larger positions.
            - Max Drawdown: Risk-off trigger; exceeds threshold → go flat until recovery.
            - Tx Cost (bps): Transaction costs applied on position changes.
            - Initial Cash: Starting equity for the backtest.

            Charts:
            - Price: Quick data sanity check.
            - Equity Curve: Simulated account value over time.
            - Metrics: Sharpe (risk-adjusted return), Max Drawdown, Final Equity.
            - Drift Diagnostics: KS p-values and PSI scores per feature.
            - Feature Distributions: Baseline vs recent overlays to visualize regime shifts.
            - Rolling Returns: Smoothed performance to observe consistency.
            """
        )

# Load data
@st.cache_data(ttl=600, show_spinner=False)
def _cached_load(source: str, start: str, end: str, interval: str) -> pd.DataFrame:
    if source == "Yahoo BTC-USD":
        return load_btc_usd(start=start, end=end, interval=interval)
    tf = "1h" if interval == "1h" else "1d"
    return load_binance_ohlcv(symbol="BTC/USDT", timeframe=tf, since=start, limit=2000)

st.subheader("Data")
with st.spinner("Loading market data..."):
    try:
        df = _cached_load(data_source, str(start), str(end), interval)
        # Flatten possible MultiIndex columns from data sources
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        st.write(f"Loaded {len(df)} rows from {data_source} ({interval}).")
        df_reset = df.reset_index()
        x_col = df.index.name or "t"
        if x_col not in df_reset.columns:
            x_col = df_reset.columns[0]
        fig_price = px.line(df_reset, x=x_col, y="price", title="BTC Price", markers=False)
        st.plotly_chart(fig_price, width="stretch")
    except Exception as e:
        st.error(f"Failed to load data: {e}")
        st.stop()

# Configs
if strategy == "Adaptive Logistic":
    strat_cfg = StrategyConfig(
        retrain_window=retrain_window,
        drift_patience=drift_patience,
        max_drawdown=max_dd,
        vol_target=vol_target,
        transaction_cost_bps=tx_cost_bps,
    )
else:
    strat_cfg = StrategyConfig(
        retrain_window=750,
        drift_patience=10,
        max_drawdown=max_dd,
        vol_target=vol_target,
        transaction_cost_bps=tx_cost_bps,
    )
bt_cfg = BacktestConfig(initial_cash=initial_cash, slippage_bps=1.0)

# Components
risk = RiskManager(max_drawdown=strat_cfg.max_drawdown, vol_target=strat_cfg.vol_target)
if strategy == "Adaptive Logistic":
    model = SklearnLogisticPredictor(C=1.0, fit_intercept=True)
    drift = PageHinkleyDriftDetector(
        delta=drift_delta, threshold=drift_threshold, min_instances=int(drift_min_instances)
    )
    feature_fn = compute_features
    signal_fn = None
    rebalance_param = 5
else:
    from tradingbot.features.feature_engineering import compute_features_long_term
    from tradingbot.strategy.long_term import LongTermSignal
    feature_fn = compute_features_long_term
    signal = LongTermSignal(
        sma_short=sma_short,
        sma_long=sma_long,
        momentum_window=60,
        momentum_threshold=momentum_threshold,
        allow_short=allow_short,
        neutral_band_pct=neutral_band_pct,
    )
    signal_fn = signal.target_position
    model = None
    drift = None
    rebalance_param = rebalance_every
    rebalance_mode_param = (
        "weekly_friday" if rebalance_mode == "Weekly (Friday)" else (
            "monthly_eom" if rebalance_mode == "Monthly (Month-End)" else None
        )
    )
    atr_stop_multiple_param = atr_stop_multiple
    use_trailing_stop_param = use_trailing_stop

# Run backtest
st.subheader("Backtest")
with st.spinner("Running backtest..."):
    result = run_event_backtest(
        df=df,
        feature_fn=feature_fn,
        model=model,
        drift_detector=drift,
        risk_manager=risk,
        transaction_cost_bps=strat_cfg.transaction_cost_bps,
        retrain_window=strat_cfg.retrain_window,
        drift_patience=strat_cfg.drift_patience,
        initial_cash=bt_cfg.initial_cash,
        signal_fn=signal_fn,
        rebalance_every=rebalance_param,
        rebalance_mode=rebalance_mode_param,
        atr_stop_multiple=atr_stop_multiple_param,
        use_trailing_stop=use_trailing_stop_param,
    )

tabs = st.tabs(["Overview", "Backtest", "Drift", "Features"])

with tabs[0]:
    c1, c2, c3 = st.columns(3)
    c1.metric("Sharpe", f"{result.metrics.get('sharpe', 0):.2f}")
    c2.metric("Max Drawdown", f"{result.metrics.get('max_drawdown', 0):.2f}")
    c3.metric("Final Equity", f"{result.metrics.get('final_equity', 0):,.0f}")
    fig_eq = px.line(result.equity_curve.reset_index(), x=result.equity_curve.index.name or "t", y=result.equity_curve.name or 0, title="Equity Curve")
    st.plotly_chart(fig_eq, width="stretch")
    dd = (result.equity_curve / result.equity_curve.cummax() - 1.0).fillna(0.0)
    fig_dd = px.area(dd.reset_index(), x=dd.index.name or "t", y=dd.name or 0, title="Drawdown", range_y=[-1, 0])
    st.plotly_chart(fig_dd, width="stretch")
    csv = result.equity_curve.to_csv().encode("utf-8")
    st.download_button("Download Equity Curve (CSV)", data=csv, file_name="equity_curve.csv", mime="text/csv")

with tabs[1]:
    st.caption("Rolling Returns (20-bar mean)")
    roll_ret = result.equity_curve.pct_change().rolling(20).mean().fillna(0.0)
    fig_roll = px.line(roll_ret.reset_index(), x=roll_ret.index.name or "t", y=roll_ret.name or 0, title="Rolling Returns")
    st.plotly_chart(fig_roll, width="stretch")

with tabs[2]:
    X, _ = compute_features(df)
    try:
        ks_df = ks_feature_drift(X, baseline_window=max(200, len(X)//3), recent_window=min(200, len(X)//3))
        psi_df = psi_feature_drift(X, baseline_window=max(200, len(X)//3), recent_window=min(200, len(X)//3))
        st.caption("KS Test (p < 0.05 => drift)")
        st.table(ks_df)
        st.caption("Population Stability Index (higher => more drift)")
        st.table(psi_df)
        if ks_df["drift"].any():
            st.warning("KS drift detected in one or more features.")
        else:
            st.success("No KS drift detected in recent window.")
    except Exception as e:
        st.error(f"Drift diagnostics error: {e}")

with tabs[3]:
    X, _ = compute_features(df)
    feat_cols = list(X.columns)
    sel_feat = st.multiselect("Select features to view", feat_cols, default=feat_cols[:2])
    if sel_feat:
        st.caption("Baseline vs Recent overlay histograms")
        baseline = X.iloc[-(max(200, len(X)//3) + min(200, len(X)//3)) : -min(200, len(X)//3)]
        recent = X.iloc[-min(200, len(X)//3) : ]
        for col in sel_feat:
            hist_df = pd.DataFrame(
                {
                    col: pd.concat([baseline[col], recent[col]]),
                    "window": ["baseline"] * len(baseline) + ["recent"] * len(recent),
                }
            )
            fig = px.histogram(hist_df, x=col, color="window", barmode="overlay", opacity=0.5, marginal="box")
            fig.update_layout(title=f"{col} — Baseline vs Recent", legend_title_text="Window")
            st.plotly_chart(fig, width="stretch")

with st.expander("About — How to Read the Outputs"):
    st.markdown(
        """
        - Equity Curve: Upward trend with contained drawdowns indicates stability and profitable adaptation.
        - Sharpe: Risk-adjusted return; higher is better (e.g., >1 strong for daily).
        - Max Drawdown: Largest peak-to-trough loss; risk manager aims to limit this.
        - KS Drift: Low p-values suggest feature distribution shifted; retraining helps adapt.
        - PSI: Larger indicates greater shift; >0.25 often considered large drift.
        - Overlay Histograms: Visualize how features change between baseline and recent windows.
        - Rolling Returns: Helps spot consistency and regime changes in recent performance.
        """
    )

st.success("Dashboard ready. Adjust parameters in the sidebar and rerun.")
