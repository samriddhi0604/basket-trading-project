import pandas as pd
from data.data_loader import fetch_data, validate_data
from analysis.cointegration import johansen_test, adf_test, calc_half_life
from analysis.metrics import *
from optimization.bayesian_opt import run_bayesian_optimization
from strategy.signals import generate_signals
from strategy.backtest import backtest
from utils.helpers import rolling_window

DEFAULT_ETFS = ["XLF", "XLE", "XLK", "XLV", "XLI", "XLU", "XLY"]


def main():
    data = fetch_data(DEFAULT_ETFS)
    valid, issues = validate_data(data)
    if not valid:
        print(f"Data issues: {issues}")
        return
    windows = rolling_window(data, 252, 63, 21)
    results = []
    for train, test in windows:
        # Johansen baseline
        weights_j, _ = johansen_test(train)
        spread_j = test.dot(weights_j)
        signals_j, _ = generate_signals(spread_j)
        eq_j, metrics_j = backtest(spread_j, signals_j)
        # Bayesian Optimization
        weights_bo, _ = run_bayesian_optimization(train, len(DEFAULT_ETFS))
        spread_bo = test.dot(weights_bo)
        signals_bo, _ = generate_signals(spread_bo)
        eq_bo, metrics_bo = backtest(spread_bo, signals_bo)
        results.append({
            'Johansen': metrics_j,
            'BO': metrics_bo
        })
    print(results)

if __name__ == "__main__":
    main()
