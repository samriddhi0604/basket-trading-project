import numpy as np
import pandas as pd
from analysis.metrics import annualized_sharpe


def objective(weights, price_data, entry_threshold=2.0, exit_threshold=0.5, transaction_cost=0.001, slippage=0.0005):
    # Normalize weights
    weights = np.array(weights)
    weights = weights / np.sum(np.abs(weights))
    spread = price_data.dot(weights)
    zscore = (spread - spread.rolling(21).mean()) / spread.rolling(21).std()
    positions = np.where(np.abs(zscore) > entry_threshold, np.sign(zscore), 0)
    positions = pd.Series(positions, index=spread.index)
    positions = positions.replace(0, np.nan).ffill().fillna(0)
    returns = spread.diff() * positions.shift(1)
    returns = returns - np.abs(returns) * (transaction_cost + slippage)
    sharpe = annualized_sharpe(returns.dropna())
    return -sharpe  # Minimization
