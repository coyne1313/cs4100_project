"""Bandit contexts (known before any retrieval) and per-arm rewards for k = 0..N."""

import numpy as np

from evaluation.metrics import FAIL_REWARD, GOLD_REWARD, SUCCESS_REWARD
from gym_env.features import content_words


def context_matrix(states, max_depth=20):
    # per question: bias, top-N tf-idf scores (zero-padded), question length
    X = np.zeros((len(states), max_depth + 2))
    for i, s in enumerate(states):
        X[i, 0] = 1.0
        X[i, 1:1 + len(s.scores)] = s.scores
        X[i, -1] = len(content_words(s.question)) / 20.0
    return X


def reward_matrix(states, step_cost, max_depth=20):
    # R[i, k] = episode_return(state_i, k): the reward of arm k (retrieve k, then stop)
    ks = np.arange(max_depth + 1)
    R = np.empty((len(states), max_depth + 1))
    for i, s in enumerate(states):
        depth = np.minimum(ks, s.max_depth)
        hits = (np.array(sorted(s.gold))[:, None] < depth).sum(axis=0) if s.gold else np.zeros_like(ks)
        R[i] = GOLD_REWARD * hits - step_cost * depth + np.where(hits == s.n_gold, SUCCESS_REWARD, FAIL_REWARD)
    return R