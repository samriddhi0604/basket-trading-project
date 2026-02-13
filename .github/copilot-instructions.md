# Comprehensive Prompt for Building Bayesian Optimization Basket Trading System

Here's a structured prompt you can use with Copilot to build this project:

---

## Project Request: Bayesian Optimization for Basket Trading Strategy

### Project Overview
Build a complete basket trading system that uses Bayesian Optimization to find optimal cointegrating weights for a portfolio of assets. The system should improve upon traditional Johansen test-based approaches by optimizing for real trading performance metrics.

### Technical Requirements

#### 1. Data Management
- Use `yfinance` to download historical price data for a basket of assets
- Default basket: 5-7 sector ETFs (e.g., XLF, XLE, XLK, XLV, XLI, XLU, XLY)
- Date range: Last 5 years of daily data
- Store data in pandas DataFrame with proper date indexing
- Include data validation and missing value handling

#### 2. Statistical Foundation
- Implement Johansen cointegration test using `statsmodels`
- Calculate baseline cointegrating weights from the test
- Implement Augmented Dickey-Fuller (ADF) test for stationarity verification
- Calculate half-life of mean reversion for the spread

#### 3. Bayesian Optimization Framework
**Libraries needed**: `scikit-optimize` or `optuna`

**Optimization objective function**:
- Input: Candidate cointegrating weights (constrained to sum to 1 or have first weight = 1)
- Process: 
  - Construct spread using weights
  - Generate trading signals (z-score based, with entry threshold ~2, exit threshold ~0)
  - Backtest on out-of-sample period
  - Calculate performance metric (Sharpe ratio as primary objective)
- Output: Negative Sharpe ratio (for minimization) or positive (for maximization)

**Constraints**:
- Weights should be normalized appropriately
- Consider long-only or long-short constraints based on strategy

**BO Parameters**:
- Number of iterations: 50-100
- Acquisition function: Expected Improvement (EI)
- Search space: Continuous weights bounded appropriately

#### 4. Trading Strategy Implementation
**Signal Generation**:
- Calculate z-score of the spread: `(spread - rolling_mean) / rolling_std`
- Entry signals: |z-score| > entry_threshold (default: 2.0)
- Exit signals: |z-score| < exit_threshold (default: 0.5)
- Position sizing: Equal weighting or proportional to confidence

**Backtesting Engine**:
- Implement vectorized backtesting for speed
- Track positions, entries, exits
- Calculate returns accounting for transaction costs (default: 10 basis points per trade)
- Handle slippage (default: 5 basis points)

#### 5. Rolling Window Evaluation
- Implement walk-forward analysis:
  - Training window: 252 days (1 year)
  - Testing window: 63 days (3 months)
  - Step size: 21 days (1 month)
- For each window:
  - Run Johansen test for baseline
  - Run Bayesian Optimization for optimal weights
  - Test both strategies on out-of-sample period
  - Record performance metrics

#### 6. Performance Metrics
Calculate and track:
- Sharpe Ratio (annualized, assuming 252 trading days)
- Sortino Ratio
- Maximum Drawdown
- Calmar Ratio (Return / Max Drawdown)
- Win Rate
- Profit Factor
- Average Trade Duration
- Mean Reversion Half-Life
- Total Return
- Annualized Volatility

#### 7. Dashboard Development
Use **Streamlit** or **Dash** to create an interactive dashboard with:

**Page 1: Data Overview**
- Asset price charts (line plots)
- Correlation heatmap
- Summary statistics table

**Page 2: Cointegration Analysis**
- Johansen test results display
- ADF test results for spread stationarity
- Baseline spread visualization with z-scores

**Page 3: Bayesian Optimization**
- BO convergence plot (objective value vs iteration)
- Comparison of Johansen weights vs BO-optimized weights (bar chart)
- Parameter importance plot if available

**Page 4: Backtest Results**
- Equity curve comparison (Johansen vs BO vs Buy-and-Hold)
- Drawdown chart
- Trade markers on spread chart
- Performance metrics comparison table
- Rolling Sharpe ratio comparison

**Page 5: Rolling Window Analysis**
- Out-of-sample Sharpe ratios over time (line plot)
- Win rate evolution
- Cumulative returns across all test windows

**Interactive Controls**:
- Asset selection (multi-select dropdown)
- Date range selector
- Parameter adjustments (entry/exit thresholds, training window size)
- Transaction cost slider
- Rerun optimization button

#### 8. Code Structure
Organize as follows:
```
project/
├── data/
│   └── data_loader.py          # yfinance data fetching
├── analysis/
│   ├── cointegration.py        # Johansen, ADF tests
│   └── metrics.py              # Performance calculations
├── optimization/
│   ├── bayesian_opt.py         # BO implementation
│   └── objective_function.py   # Objective for BO
├── strategy/
│   ├── signals.py              # Signal generation
│   └── backtest.py             # Backtesting engine
├── dashboard/
│   └── app.py                  # Streamlit/Dash app
├── utils/
│   └── helpers.py              # Utility functions
├── main.py                     # Orchestration script
└── requirements.txt
```

#### 9. Required Libraries
```
pandas
numpy
yfinance
statsmodels
scikit-optimize  # or optuna
matplotlib
seaborn
plotly
streamlit  # or dash
scipy
```

### Deliverables
1. Complete working codebase following the structure above
2. Requirements.txt file
3. README.md with:
   - Project description
   - Installation instructions
   - Usage examples
   - Parameter explanations
4. Running dashboard accessible via `streamlit run dashboard/app.py`
5. Example output showing BO outperforming Johansen baseline

### Success Criteria
- Code runs without errors
- Bayesian Optimization completes in reasonable time (<10 minutes for 50 iterations)
- Dashboard displays all requested visualizations
- BO-optimized strategy shows measurable improvement over baseline in at least 60% of rolling windows
- Clear documentation of results and methodology

### Optional Enhancements
- Multi-objective optimization (Sharpe + Max Drawdown)
- Hyperparameter tuning for entry/exit thresholds via nested BO
- Real-time data updates
- Export functionality for backtest results
- Monte Carlo simulation for robustness testing

---

**Please implement this complete system with clean, well-commented code, following software engineering best practices. Start with the data loading and cointegration analysis modules, then build up to the optimization and dashboard components.**
