import pandas as pd
import numpy as np

def rolling_window(df: pd.DataFrame, train_size: int, test_size: int, step_size: int):
    n = len(df)
    windows = []
    for start in range(0, n - train_size - test_size + 1, step_size):
        train = df.iloc[start:start+train_size]
        test = df.iloc[start+train_size:start+train_size+test_size]
        windows.append((train, test))
    return windows
