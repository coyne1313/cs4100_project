"""Linear contextual-bandit learners over arms k = 0..N, plus a full-information upper bound."""

import numpy as np


class LinUCB:
    """Disjoint LinUCB: one ridge model per arm, optimism bonus alpha * sqrt(x' A^-1 x)."""

    def __init__(self, n_arms, dim, alpha=0.5, reg=1.0):
        self.alpha = alpha
        # A^-1 kept directly via Sherman-Morrison so each round is O(arms * dim^2)
        self.A_inv = np.repeat(np.eye(dim)[None] / reg, n_arms, axis=0)
        self.b = np.zeros((n_arms, dim))

    def theta(self):
        return np.einsum('aij,aj->ai', self.A_inv, self.b)

    def select(self, x, rng=None):
        bonus = np.sqrt(np.einsum('i,aij,j->a', x, self.A_inv, x))
        return int(np.argmax(self.theta() @ x + self.alpha * bonus))

    def update(self, x, arm, reward):
        A_inv = self.A_inv[arm]
        Ax = A_inv @ x
        self.A_inv[arm] = A_inv - np.outer(Ax, Ax) / (1.0 + x @ Ax)
        self.b[arm] += reward * x

    def predict(self, X):
        # greedy arm per context (no exploration bonus) for evaluation
        return np.argmax(X @ self.theta().T, axis=1)


class EpsilonGreedy(LinUCB):
    """Same per-arm ridge models, but explores uniformly with probability epsilon."""

    def __init__(self, n_arms, dim, epsilon=0.1, reg=1.0):
        super().__init__(n_arms, dim, alpha=0.0, reg=reg)
        self.epsilon, self.n_arms = epsilon, n_arms

    def select(self, x, rng=None):
        if rng.random() < self.epsilon:
            return int(rng.integers(self.n_arms))
        return int(np.argmax(self.theta() @ x))


class FullInfoRidge:
    """Sees every arm's reward for each training context (possible offline only): an upper bound."""

    def __init__(self, reg=1.0):
        self.reg = reg

    def fit(self, X, R):
        # one closed-form ridge solve shared by all arms
        d = X.shape[1]
        self.W = np.linalg.solve(X.T @ X + self.reg * np.eye(d), X.T @ R)
        return self

    def predict(self, X):
        return np.argmax(X @ self.W, axis=1)


def run_online(learner, X, R, epochs=3, seed=0):
    # bandit feedback: each round shows one context, the learner sees only its chosen arm's reward
    rng = np.random.default_rng(seed)
    rewards = []
    for _ in range(epochs):
        for i in rng.permutation(len(X)):
            arm = learner.select(X[i], rng)
            learner.update(X[i], arm, R[i, arm])
            rewards.append(R[i, arm])
    # reward received each round (the learning curve)
    return np.array(rewards)