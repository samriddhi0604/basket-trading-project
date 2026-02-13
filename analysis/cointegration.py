import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from statsmodels.tsa.stattools import adfuller


def johansen_test(df: pd.DataFrame, det_order: int = 0, k_ar_diff: int = 1):
    result = coint_johansen(df, det_order, k_ar_diff)
    weights = result.evec[:, 0]
    return weights, result


def adf_test(series: pd.Series):
    adf_result = adfuller(series)
    return {
        'adf_stat': adf_result[0],
        'p_value': adf_result[1],
        'used_lag': adf_result[2],
        'n_obs': adf_result[3],
        'critical_values': adf_result[4],
        'icbest': adf_result[5]
    }


def calc_half_life(spread: pd.Series) -> float:
    spread_lag = spread.shift(1)
    delta = spread - spread_lag
    spread_lag = spread_lag.dropna()
    delta = delta.dropna()
    reg = np.polyfit(spread_lag, delta, 1)
    halflife = -np.log(2) / reg[0] if reg[0] != 0 else np.nan
    return halflife
