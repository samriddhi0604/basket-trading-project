import numpy as np
import pandas as pd

def generate_signals(spread: pd.Series, entry_threshold=2.0, exit_threshold=0.5):
    zscore = (spread - spread.rolling(21).mean()) / spread.rolling(21).std()
    entry = np.abs(zscore) > entry_threshold
    exit = np.abs(zscore) < exit_threshold
    signals = pd.Series(0, index=spread.index)
    signals[entry] = np.sign(zscore[entry])
    signals[exit] = 0
    signals = signals.replace(0, np.nan).ffill().fillna(0)
    return signals, zscore
