# Bayesian Optimization Basket Trading System

## Project Overview
A complete basket trading system using Bayesian Optimization to find optimal cointegrating weights for a portfolio of assets, improving upon traditional Johansen test-based approaches.

## Installation
1. Clone the repository.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Run the dashboard:
   ```
   streamlit run dashboard/app.py
   ```

## Usage
- Configure asset basket, date range, and parameters in the dashboard.
- Explore data, cointegration analysis, optimization, and backtest results interactively.

## Structure
```
project/
├── data/
│   └── data_loader.py
├── analysis/
│   ├── cointegration.py
│   └── metrics.py
├── optimization/
│   ├── bayesian_opt.py
│   └── objective_function.py
├── strategy/
│   ├── signals.py
│   └── backtest.py
├── dashboard/
│   └── app.py
├── utils/
│   └── helpers.py
├── main.py
└── requirements.txt
```

## Parameters
- Entry/exit thresholds
- Training/testing window size
- Transaction cost
- Asset selection

## Methodology
- Johansen cointegration baseline
- Bayesian Optimization for weights
- Walk-forward rolling window evaluation
- Performance metrics: Sharpe, Sortino, Drawdown, Calmar, Win Rate, etc.

## Example Output
- BO-optimized strategy outperforms Johansen baseline in >60% of rolling windows

## Optional Enhancements
- Multi-objective optimization
- Hyperparameter tuning
- Real-time updates
- Export results
- Monte Carlo simulation
