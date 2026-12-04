"""Gymnasium env: one episode = one QASC question; each step either retrieves the next
TF-IDF candidate or stops. Rewards follow the proposal (Section 4)."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from gym_env.features import N_FEATURES, content_words, state_features
from evaluation.metrics import FAIL_REWARD, GOLD_REWARD, SUCCESS_REWARD
from retrieval.cache import CACHE_DIR, load_split

# action ids
STOP, RETRIEVE = 0, 1


class RetrievalStopEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, states, step_cost=0.1, max_depth=None):
        super().__init__()
        self.states = list(states)
        self.step_cost = step_cost
        # N used to normalize depth; defaults to the longest candidate list
        self.max_depth = max_depth or max(s.max_depth for s in self.states)
        self.action_space = spaces.Discrete(2)
        # per-question tokens computed once, not every step
        self._q_words = [content_words(s.question) for s in self.states]
        # finite bounds: ratios/scores <= 1, cum_score <= N, question_length <= longest question
        high = np.ones(N_FEATURES, dtype=np.float32)
        high[4] = self.max_depth
        high[7] = max(1.0, max(len(q) for q in self._q_words) / 20.0)
        self.observation_space = spaces.Box(0.0, high, dtype=np.float32)
        self._s_words = [[content_words(x) for x in s.sentences] for s in self.states]
        self._scores = [np.asarray(s.scores, dtype=np.float32) for s in self.states]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # options={'index': i} replays a specific question (used for evaluation)
        if options and 'index' in options:
            self.idx = int(options['index'])
        else:
            self.idx = int(self.np_random.integers(len(self.states)))
        self.state = self.states[self.idx]
        self.t, self.hits = 0, 0
        self.covered = set()
        return self._obs(), self._info()

    def step(self, action):
        reward, terminated = 0.0, False
        if action == RETRIEVE:
            # retrieve candidate t; +1 if it is a gold fact, minus the step cost
            is_gold = self.t in self.state.gold
            self.hits += is_gold
            self.covered |= self._q_words[self.idx] & self._s_words[self.idx][self.t]
            self.t += 1
            reward += GOLD_REWARD * is_gold - self.step_cost
            # running out of candidates counts as Stop
            terminated = self.t >= self.state.max_depth
        else:
            terminated = True
        if terminated:
            reward += SUCCESS_REWARD if self.hits == self.state.n_gold else FAIL_REWARD
        return self._obs(), float(reward), terminated, False, self._info()

    def _obs(self):
        obs = state_features(self._scores[self.idx], self.t, self.max_depth,
                             self._q_words[self.idx], self.covered)
        # clip float rounding (e.g. cosine 1.0000001) into the declared box
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def _info(self):
        # labels only appear in info (for logging), never in the observation
        return {'question_id': self.state.question_id, 'depth': self.t, 'hits': self.hits,
                'success': self.hits == self.state.n_gold}


def make_env(split='train', step_cost=0.1, cache_dir=CACHE_DIR):
    # env over a cached split, e.g. make_env('train', step_cost=0.1)
    return RetrievalStopEnv(load_split(split, cache_dir), step_cost=step_cost)


def rollout_depths(env, policy):
    # run `policy(obs) -> action` once on every question in order; returns depths, returns
    depths, returns = [], []
    for i in range(len(env.states)):
        obs, info = env.reset(options={'index': i})
        total, done = 0.0, False
        while not done:
            obs, r, done, _, info = env.step(policy(obs))
            total += r
        depths.append(info['depth'])
        returns.append(total)
    return depths, returns