import numpy as np
import pandas as pd
from analysis.metrics import annualized_sharpe, sortino_ratio, max_drawdown, calmar_ratio, win_rate, profit_factor, avg_trade_duration, annualized_volatility

def backtest(spread: pd.Series, signals: pd.Series, transaction_cost=0.001, slippage=0.0005):
    positions = signals.shift(1)
    returns = spread.diff() * positions
    returns = returns - np.abs(returns) * (transaction_cost + slippage)
    equity_curve = returns.cumsum()
    metrics = {
        'Sharpe': annualized_sharpe(returns.dropna()),
        'Sortino': sortino_ratio(returns.dropna()),
        'Max Drawdown': max_drawdown(equity_curve),
        'Calmar': calmar_ratio(equity_curve.iloc[-1], max_drawdown(equity_curve)),
        'Win Rate': win_rate(returns.dropna()),
        'Profit Factor': profit_factor(returns.dropna()),
        'Avg Trade Duration': avg_trade_duration(pd.Series([1])),  # Placeholder
        'Total Return': equity_curve.iloc[-1],
        'Annualized Volatility': annualized_volatility(returns.dropna())
    }
    return equity_curve, metrics
