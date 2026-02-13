import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from data.data_loader import fetch_data, validate_data
from analysis.cointegration import johansen_test, adf_test, calc_half_life
from analysis.metrics import *
from optimization.bayesian_opt import run_bayesian_optimization
from strategy.signals import generate_signals
from strategy.backtest import backtest
from utils.helpers import rolling_window
import warnings
import io
import contextlib

st.set_page_config(page_title="Basket Trading Dashboard", layout="wide")

# Sidebar controls
assets = st.sidebar.multiselect("Select Assets", ["XLF", "XLE", "XLK", "XLV", "XLI", "XLU", "XLY"], default=["XLF", "XLE", "XLK", "XLV", "XLI", "XLU", "XLY"])
date_range = st.sidebar.date_input("Date Range", [pd.Timestamp.today() - pd.Timedelta(days=5*365), pd.Timestamp.today()])
entry_threshold = st.sidebar.slider("Entry Threshold", 1.0, 3.0, 2.0, 0.1)
exit_threshold = st.sidebar.slider("Exit Threshold", 0.0, 1.0, 0.5, 0.05)
train_size = st.sidebar.slider("Training Window (days)", 100, 500, 252, 1)
test_size = st.sidebar.slider("Testing Window (days)", 30, 252, 63, 1)
step_size = st.sidebar.slider("Step Size (days)", 5, 63, 21, 1)
transaction_cost = st.sidebar.slider("Transaction Cost (bps)", 0, 50, 10, 1) / 10000
slippage = st.sidebar.slider("Slippage (bps)", 0, 20, 5, 1) / 10000
rerun = st.sidebar.button("Rerun Optimization")

# Data Overview
st.header("Data Overview")
data = fetch_data(assets, str(date_range[0]), str(date_range[1]))
st.line_chart(data)
st.subheader("Correlation Heatmap")
st.write(px.imshow(data.corr(), color_continuous_scale='RdBu'))
st.subheader("Summary Statistics")
st.write(data.describe())

# Cointegration Analysis
st.header("Cointegration Analysis")
if data.empty or data.shape[0] < 30:
    st.error("Insufficient data loaded. Please check asset selection and date range.")
    st.stop()
try:
    weights_j, johansen_result = johansen_test(data)
    spread_j = data.dot(weights_j)
    st.line_chart(spread_j)
    st.subheader("Johansen Weights")
    st.bar_chart(pd.Series(weights_j, index=data.columns))
    st.subheader("ADF Test (Spread)")
    st.write(adf_test(spread_j))
    st.subheader("Half-life of Mean Reversion")
    st.write(calc_half_life(spread_j))
except Exception as e:
    st.error(f"Cointegration analysis failed: {e}")
    st.stop()

# Bayesian Optimization
st.header("Bayesian Optimization")
bo_iter = max(10, len(assets) * 10)
bo_warnings = io.StringIO()
with warnings.catch_warnings(record=True) as wlist, contextlib.redirect_stdout(bo_warnings):
    warnings.simplefilter("always")
    try:
        if rerun:
            weights_bo, bo_result = run_bayesian_optimization(data, len(assets), bo_iter, entry_threshold, exit_threshold)
        else:
            weights_bo, bo_result = run_bayesian_optimization(data, len(assets), bo_iter, entry_threshold, exit_threshold)
        st.subheader("BO Convergence Plot")
        st.line_chart(bo_result.func_vals)
        st.subheader("BO Weights vs Johansen Weights")
        st.bar_chart(pd.DataFrame({"Johansen": weights_j, "BO": weights_bo}, index=data.columns))
    except Exception as e:
        st.error(f"Bayesian optimization failed: {e}")
        st.stop()
    # Show warnings and captured output
    warn_msgs = [str(w.message) for w in wlist]
    bo_stdout = bo_warnings.getvalue()
    if warn_msgs or bo_stdout:
        st.subheader("Bayesian Optimization Warnings & Info")
        if warn_msgs:
            st.write("**Warnings:**")
            for msg in warn_msgs:
                st.write(msg)
        if bo_stdout:
            st.write("**Output:**")
            st.code(bo_stdout)

# Backtest Results
st.header("Backtest Results")
try:
    signals_j, zscore_j = generate_signals(spread_j, entry_threshold, exit_threshold)
    eq_j, metrics_j = backtest(spread_j, signals_j, transaction_cost, slippage)
    spread_bo = data.dot(weights_bo)
    signals_bo, zscore_bo = generate_signals(spread_bo, entry_threshold, exit_threshold)
    eq_bo, metrics_bo = backtest(spread_bo, signals_bo, transaction_cost, slippage)
    st.subheader("Equity Curve Comparison")
    st.line_chart(pd.DataFrame({"Johansen": eq_j, "BO": eq_bo}))
    st.subheader("Drawdown Chart")
    st.line_chart(pd.DataFrame({"Johansen": eq_j.cummax() - eq_j, "BO": eq_bo.cummax() - eq_bo}))
    st.subheader("Performance Metrics")
    st.write(pd.DataFrame({"Johansen": metrics_j, "BO": metrics_bo}))
except Exception as e:
    st.error(f"Backtest failed: {e}")
    st.stop()

# Rolling Window Analysis
st.header("Rolling Window Analysis")
windows = rolling_window(data, train_size, test_size, step_size)
st.info(f"Rolling window count: {len(windows)}")
if len(windows) > 0:
    st.info(f"First window shapes: train {windows[0][0].shape}, test {windows[0][1].shape}")
if len(windows) == 0:
    st.warning("Not enough data for rolling window analysis. Adjust your date range or window sizes.")
else:
    rolling_results = []
    for train, test in windows:
        if train.shape[0] < len(assets) + 2 or test.shape[0] < 10:
            continue
        try:
            weights_j, _ = johansen_test(train)
            spread_j = test.dot(weights_j)
            signals_j, _ = generate_signals(spread_j, entry_threshold, exit_threshold)
            eq_j, metrics_j = backtest(spread_j, signals_j, transaction_cost, slippage)
            weights_bo, _ = run_bayesian_optimization(train, len(assets), bo_iter, entry_threshold, exit_threshold)
            spread_bo = test.dot(weights_bo)
            signals_bo, _ = generate_signals(spread_bo, entry_threshold, exit_threshold)
            eq_bo, metrics_bo = backtest(spread_bo, signals_bo, transaction_cost, slippage)
            rolling_results.append({"Johansen": metrics_j, "BO": metrics_bo})
        except Exception as e:
            st.warning(f"Rolling window error: {e}")
            continue
    if not rolling_results:
        st.warning("No valid rolling windows. Try smaller window sizes or a longer date range.")
    else:
        sharpe_j = [r["Johansen"].get("Sharpe", np.nan) for r in rolling_results]
        sharpe_bo = [r["BO"].get("Sharpe", np.nan) for r in rolling_results]
        st.subheader("Out-of-sample Sharpe Ratios")
        st.line_chart(pd.DataFrame({"Johansen": sharpe_j, "BO": sharpe_bo}))
        win_rate_bo = sum([(r["BO"].get("Sharpe", np.nan) > r["Johansen"].get("Sharpe", np.nan)) for r in rolling_results if not np.isnan(r["BO"].get("Sharpe", np.nan)) and not np.isnan(r["Johansen"].get("Sharpe", np.nan))])
        denom = sum([not np.isnan(r["BO"].get("Sharpe", np.nan)) and not np.isnan(r["Johansen"].get("Sharpe", np.nan)) for r in rolling_results])
        if denom > 0:
            st.subheader("BO Outperforms Johansen in {:.0%} of windows".format(win_rate_bo/denom))
        else:
            st.warning("No valid Sharpe ratios to compare in rolling windows.")
