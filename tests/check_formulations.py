"""Sanity checks for the bandit and optimal-stopping formulations.

Run from the repo root (after retrieval.build_cache):  python -m tests.check_formulations
"""

import dataclasses
import numpy as np

from bandits.context import context_matrix, reward_matrix
from bandits.learners import LinUCB
from evaluation.metrics import episode_return
from gym_env import RetrievalStopEnv
from gym_env.retrieval_env import rollout_depths
from retrieval.cache import load_split
from stopping.lsm import fit_lsm, path_features

STEP_COST = 0.1


def check_reward_matrix(states):
    # every arm's reward equals the shared episode_return
    R = reward_matrix(states, STEP_COST)
    expected = [[episode_return(s, k, STEP_COST) for k in range(R.shape[1])] for s in states]
    assert np.allclose(R, expected), 'reward_matrix != episode_return'
    print('bandit: reward matrix matches episode_return')


def check_context_has_no_labels(states):
    # contexts are built from scores and question text only
    blind = [dataclasses.replace(s, gold=frozenset(), gold_ranks=(0, 1)) for s in states]
    assert np.array_equal(context_matrix(states), context_matrix(blind)), 'context depends on labels'
    print('bandit: contexts never depend on gold labels')


def check_linucb_inverse(states):
    # Sherman-Morrison A^-1 stays equal to the direct inverse
    X, R = context_matrix(states), reward_matrix(states, STEP_COST)
    A = np.repeat(np.eye(X.shape[1])[None], R.shape[1], axis=0)
    rng = np.random.default_rng(0)
    model = LinUCB(R.shape[1], X.shape[1], alpha=0.5, reg=1.0)
    for i in rng.permutation(len(X)):
        arm = model.select(X[i], rng)
        model.update(X[i], arm, R[i, arm])
        A[arm] += np.outer(X[i], X[i])
    assert np.allclose(model.A_inv, np.linalg.inv(A), atol=1e-8), 'LinUCB inverse drifted'
    print('bandit: LinUCB incremental inverse matches direct inverse')


def check_lsm_matches_env(train, states):
    # the stopping rule gives the same depths offline and when rolled out in the Gym env
    model = fit_lsm(train, STEP_COST)
    offline = model.stop_depths(path_features(states))
    online, _ = rollout_depths(RetrievalStopEnv(states, STEP_COST), model.env_policy())
    assert np.array_equal(offline, online), 'LSM offline/env depth mismatch'
    print('stopping: LSM depths match Gym env rollouts')


def main():
    train, val = load_split('train'), load_split('val')
    check_reward_matrix(val)
    check_context_has_no_labels(val)
    check_linucb_inverse(val[:400])
    check_lsm_matches_env(train, val)
    print('all formulation checks passed')


if __name__ == '__main__':
    main()