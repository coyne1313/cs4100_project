"""Stopping-depth rules that ignore learning: fixed k, score threshold, and oracle."""

import numpy as np

from evaluation.metrics import episode_return


def fixed_k_depths(states, k):
    # same k for every question (capped at the candidates available)
    return [min(k, s.max_depth) for s in states]


def threshold_depth(scores, tau, min_k=1):
    # scores are non-increasing, so "retrieve while next >= tau" = count of scores >= tau
    return max(min(min_k, len(scores)), int(np.sum(np.asarray(scores) >= tau)))


def threshold_depths(states, tau, min_k=1):
    return [threshold_depth(s.scores, tau, min_k) for s in states]


def oracle_depths(states):
    # stop right after the last gold in the top-N (0 if none made it); uses labels
    return [max(s.gold) + 1 if s.gold else 0 for s in states]


def tau_grid(states, n=60):
    # candidate cutoffs: quantiles of every cached score, plus 0 and above-max
    scores = np.concatenate([s.scores for s in states])
    return np.unique(np.r_[0.0, np.quantile(scores, np.linspace(0, 1, n)), scores.max() + 1e-9])


def mean_return(states, depths, step_cost):
    return float(np.mean([episode_return(s, k, step_cost) for s, k in zip(states, depths)]))


def tune_fixed_k(states, step_cost, max_depth):
    # k with the best mean return on the tuning split
    return max(range(1, max_depth + 1),
               key=lambda k: mean_return(states, fixed_k_depths(states, k), step_cost))


def tune_threshold(states, step_cost, grid=None):
    # cutoff with the best mean return on the tuning split
    grid = tau_grid(states) if grid is None else grid
    return float(max(grid, key=lambda t: mean_return(states, threshold_depths(states, t), step_cost)))