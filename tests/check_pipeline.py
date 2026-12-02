"""Sanity checks for the cached splits, the shared reward, and the Gym env.

Run from the repo root (after retrieval.build_cache):  python -m tests.check_pipeline
"""

import dataclasses

import numpy as np
from gymnasium.utils.env_checker import check_env

from baselines.static_k import threshold_depths
from evaluation.metrics import episode_return
from gym_env import RETRIEVE, STOP, RetrievalStopEnv
from gym_env.retrieval_env import rollout_depths
from retrieval.cache import load_split

SPLITS = ('train', 'val', 'test')
STEP_COST = 0.1


def check_cache(name, states):
    ids = [s.question_id for s in states]
    # one record per question
    assert len(ids) == len(set(ids)), f'{name}: duplicate question ids'
    for s in states:
        # scores sorted best-first, one per sentence
        assert len(s.scores) == len(s.sentences) and np.all(np.diff(s.scores) <= 1e-12)
        # gold indices are exactly the gold ranks that landed inside the top-N
        assert s.gold == {r for r in s.gold_ranks if r < s.max_depth}
        assert s.n_gold == 2 and len(set(s.gold_ranks)) == 2
    print(f'{name}: cache ok ({len(states)} questions)')
    return set(ids)


def check_env_matches_reward(states):
    env = RetrievalStopEnv(states, step_cost=STEP_COST)
    check_env(env, skip_render_check=True)
    rng = np.random.default_rng(0)
    policies = {
        'fixed-k=5': lambda o: RETRIEVE if round(o[0] * env.max_depth) < 5 else STOP,
        'random': lambda o: int(rng.integers(2)),
        'always-retrieve': lambda o: RETRIEVE,
    }
    # env episode totals must equal the offline reward used by the baselines
    for label, policy in policies.items():
        depths, returns = rollout_depths(env, policy)
        expected = [episode_return(s, k, STEP_COST) for s, k in zip(states, depths)]
        assert np.allclose(returns, expected), f'env return mismatch: {label}'
    # a next_score threshold policy in the env stops where the offline baseline does
    tau = 0.05
    depths, _ = rollout_depths(env, lambda o: RETRIEVE if o[0] == 0 or o[2] >= tau else STOP)
    assert depths == threshold_depths(states, tau), 'threshold depth mismatch'
    print('env: check_env ok, returns match episode_return, threshold depths match')


def check_no_label_leak(states, n=200):
    # observations are identical when gold labels are removed
    real = RetrievalStopEnv(states[:n])
    blind = RetrievalStopEnv([dataclasses.replace(s, gold=frozenset()) for s in states[:n]])
    for i in range(n):
        o1, _ = real.reset(options={'index': i})
        o2, _ = blind.reset(options={'index': i})
        done = False
        while not done:
            assert np.array_equal(o1, o2), 'observation depends on gold labels'
            o1, _, done, _, _ = real.step(RETRIEVE)
            o2, *_ = blind.step(RETRIEVE)
    print('env: observations never depend on gold labels')


def main():
    splits = {name: load_split(name) for name in SPLITS}
    ids = {name: check_cache(name, states) for name, states in splits.items()}
    # no question shared across splits
    assert not (ids['train'] & ids['val'] or ids['train'] & ids['test'] or ids['val'] & ids['test'])
    print('splits: disjoint')
    check_env_matches_reward(splits['test'])
    check_no_label_leak(splits['test'])
    print('all checks passed')


if __name__ == '__main__':
    main()