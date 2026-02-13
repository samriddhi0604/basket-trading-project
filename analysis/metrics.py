import numpy as np
import pandas as pd

def annualized_sharpe(returns: pd.Series, periods: int = 252) -> float:
    return np.sqrt(periods) * returns.mean() / returns.std() if returns.std() != 0 else np.nan

def sortino_ratio(returns: pd.Series, periods: int = 252) -> float:
    downside = returns[returns < 0].std()
    return np.sqrt(periods) * returns.mean() / downside if downside != 0 else np.nan

def max_drawdown(equity_curve: pd.Series) -> float:
    roll_max = equity_curve.cummax()
    drawdown = equity_curve / roll_max - 1
    return drawdown.min()

def calmar_ratio(total_return: float, max_dd: float) -> float:
    return total_return / abs(max_dd) if max_dd != 0 else np.nan

def win_rate(trades: pd.Series) -> float:
    wins = trades[trades > 0].count()
    total = trades.count()
    return wins / total if total > 0 else np.nan

def profit_factor(trades: pd.Series) -> float:
    gross_profit = trades[trades > 0].sum()
    gross_loss = -trades[trades < 0].sum()
    return gross_profit / gross_loss if gross_loss != 0 else np.nan

def avg_trade_duration(trade_durations: pd.Series) -> float:
    return trade_durations.mean() if not trade_durations.empty else np.nan

def annualized_volatility(returns: pd.Series, periods: int = 252) -> float:
    return returns.std() * np.sqrt(periods)
