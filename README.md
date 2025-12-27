# Adaptive Quant Trading System with Concept Drift Detection

An automated quantitative trading system that detects market regime shifts and adapts predictive models in response to concept drift, with rigorous statistical evaluation and risk controls.

## Architecture

Market Data → Feature Engineering → Prediction Model
            ↘ Drift Detection ↗
Prediction → Strategy Logic → Risk Manager → Execution Simulator

## Key Modules
- Data: loaders and synthetic generators
- Features: interpretable signals (returns, volatility, momentum)
- Models: clean predictors (LogisticRegression, etc.)
- Drift: statistical and online detectors (Page-Hinkley)
- Strategy: adaptive logic and retraining triggers
- Risk: drawdown limits, vol-adjusted sizing
- Backtester: event-driven simulation with costs
- Metrics: Sharpe, Sortino, MDD, hit rate

## Capabilities Overview

- Data: BTC via Yahoo Finance and Binance (daily/hourly); exposes price, high, low for ATR.
- Features: short-term (returns, vol, momentum, RSI) and long-term (SMA 50/200, 60/120 momentum, 60-day vol, ATR-14).
- Models: adaptive logistic classifier with Page-Hinkley drift-triggered retraining; rule-based long-term SMA/momentum strategy.
- Drift: Page-Hinkley (online), KS/PSI (stat tests), CUSUM (simple). Drift can retrain models; diagnostics visible in the dashboard.
- Risk: volatility targeting, max-drawdown risk-off, ATR stops and optional trailing stops.
- Backtesting: event-driven loop, transaction costs; calendar-aligned rebalancing (weekly Friday, monthly EOM, or every N days).
- Evaluation: Sharpe/MDD in app, walk-forward example script.
- Frontend: Streamlit dashboard with tabs (Overview, Backtest, Drift, Features), Plotly charts, CSV download.

## Quickstart (BTC)

1) Install deps

```bash
python -m pip install -r requirements.txt
```

2) Editable install

```bash
python -m pip install -e .
```

3) Run BTC demo

```bash
python examples/quickstart.py
```

4) Run Long-Term (daily) strategy demo

```bash
python examples/longterm.py
```

5) Walk-forward evaluation (daily)

```bash
python examples/walkforward.py
```

## Frontend Dashboard

Launch the Streamlit UI to explore BTC results interactively:

```bash
python -m streamlit run apps/dashboard.py
```

- Strategy selector: choose "Adaptive Logistic" (short-term, model-based) or "Long-Term SMA Momentum" (daily rule-based).
- Long-term controls: SMA short/long, momentum threshold, allow short, neutral band, rebalance mode (weekly/monthly/every N days), ATR stop multiple, trailing stop.
- Drift tab: KS/PSI tables and alerts; Feature tab: baseline vs recent overlays.

## Next Steps
- Add equities adapters (Alpaca/Polygon) and additional assets
- Expand drift detectors (ADWIN, DDM/EDDM) and performance-based triggers
- Additional metrics (Sortino, hit rate, turnover, Calmar) and bootstrapped Sharpe
- Latency + slippage modeling and optional FastAPI/Docker