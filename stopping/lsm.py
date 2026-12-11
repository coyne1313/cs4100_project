"""Optimal stopping by least-squares backward induction (Longstaff-Schwartz).

At depth t the agent sees the same 8 features as the Gym env. Working backward from
t = N, a ridge regression per depth estimates the advantage of stopping now over
continuing with the already-fitted later rule; stop at the first t where it is >= 0.
"""

import numpy as np
from sklearn.preprocessing import PolynomialFeatures

from bandits.context import reward_matrix
from gym_env import RETRIEVE, STOP
from gym_env.features import content_words, state_features


def path_features(states, max_depth=20):
    # F[t, i] = env observation for question i after t retrievals, t = 0..N
    F = np.zeros((max_depth + 1, len(states), 8), dtype=np.float32)
    for i, s in enumerate(states):
        scores = np.asarray(s.scores, dtype=np.float32)
        q_words, covered = content_words(s.question), set()
        for t in range(max_depth + 1):
            F[t, i] = state_features(scores, min(t, s.max_depth), max_depth, q_words, covered)
            if t < s.max_depth:
                covered |= q_words & content_words(s.sentences[t])
    return F


class LSMStopper:
    def __init__(self, reg=1.0, degree=2):
        self.reg = reg
        # quadratic basis of the 8 observed features
        self.basis = PolynomialFeatures(degree)

    def _phi(self, F_t):
        return self.basis.fit_transform(F_t)

    def fit(self, F, G):
        # F: path features (N+1, n, 8); G: payoff G[i, t] of stopping at depth t (training labels)
        T = F.shape[0] - 1
        # payoff realized by the current rule from t+1 onward (forced stop at N)
        future = G[:, T].copy()
        self.w = [None] * T
        for t in range(T - 1, -1, -1):
            phi = self._phi(F[t])
            # regress the realized advantage of stopping at t vs. continuing
            adv = G[:, t] - future
            self.w[t] = np.linalg.solve(phi.T @ phi + self.reg * np.eye(phi.shape[1]), phi.T @ adv)
            stop = phi @ self.w[t] >= 0
            future = np.where(stop, G[:, t], future)
        return self

    def should_stop(self, t, F_t):
        # vectorized decision at depth t for a batch of observations
        if t >= len(self.w):
            return np.ones(len(F_t), dtype=bool)
        return self._phi(F_t) @ self.w[t] >= 0

    def stop_depths(self, F):
        # first depth where the rule says stop (N if never)
        T = F.shape[0] - 1
        depths = np.full(F.shape[1], T)
        undecided = np.ones(F.shape[1], dtype=bool)
        for t in range(T):
            stop = undecided & self.should_stop(t, F[t])
            depths[stop] = t
            undecided &= ~stop
        return depths

    def env_policy(self, max_depth=20):
        # same rule as an obs -> action function for gym_env rollouts
        def policy(obs):
            t = int(round(obs[0] * max_depth))
            return STOP if self.should_stop(t, obs[None])[0] else RETRIEVE
        return policy


def fit_lsm(states, step_cost, reg=1.0, degree=2):
    return LSMStopper(reg, degree).fit(path_features(states), reward_matrix(states, step_cost))