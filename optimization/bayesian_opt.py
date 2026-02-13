import numpy as np
import pandas as pd
from skopt import gp_minimize
from optimization.objective_function import objective


def run_bayesian_optimization(price_data, n_assets, n_iter=50, entry_threshold=2.0, exit_threshold=0.5):
    bounds = [(-2, 2)] * n_assets
    def obj(weights):
        return objective(weights, price_data, entry_threshold, exit_threshold)
    result = gp_minimize(obj, bounds, n_calls=n_iter, acq_func='EI')
    best_weights = np.array(result.x)
    best_weights = best_weights / np.sum(np.abs(best_weights))
    return best_weights, result
