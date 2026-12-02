"""Evidence-recall metrics and the proposal's episode return for a stopping depth k."""

import numpy as np

# reward constants from the proposal (Section 4)
GOLD_REWARD = 1.0      # retrieve step that lands a gold fact
SUCCESS_REWARD = 2.0   # stop with both facts retrieved
FAIL_REWARD = -1.0     # stop without both facts


def gold_hits(state, k):
    # gold facts among the first k candidates
    return sum(1 for i in state.gold if i < k)


def episode_return(state, k, step_cost):
    # undiscounted return of retrieving k sentences then stopping (max depth counts as stop)
    hits = gold_hits(state, k)
    terminal = SUCCESS_REWARD if hits == state.n_gold else FAIL_REWARD
    return GOLD_REWARD * hits - step_cost * k + terminal


def recall_ceiling(states):
    # best achievable full recall: both golds made the top-N
    return float(np.mean([len(s.gold) == s.n_gold for s in states]))


def evaluate(states, depths, step_cost=None):
    # metrics for one policy given its stopping depth per question
    depths = np.asarray(depths, dtype=int)
    hits = np.array([gold_hits(s, k) for s, k in zip(states, depths)])
    n_gold = np.array([s.n_gold for s in states])
    out = {
        'full_recall': float(np.mean(hits == n_gold)),
        'partial_recall': float(np.mean(hits / n_gold)),
        'avg_depth': float(depths.mean()),
        'std_depth': float(depths.std()),
        # micro precision: gold retrieved / sentences retrieved
        'precision': float(hits.sum() / max(depths.sum(), 1)),
    }
    if step_cost is not None:
        out['mean_return'] = float(np.mean([episode_return(s, k, step_cost)
                                            for s, k in zip(states, depths)]))
    return out


def retrieval_diagnostics(states, top=5):
    # how often the ranker alone puts both golds in the top-N / top-`top` / top-2 (from eval.py)
    n = len(states)
    if n == 0:
        return {'n': 0, 'both_present': 0.0, f'both_in_top{top}': 0.0, 'both_first': 0.0}
    both = [s for s in states if len(s.gold) == s.n_gold]
    return {
        'n': n,
        'both_present': len(both) / n,
        f'both_in_top{top}': sum(max(s.gold) < top for s in both) / n,
        'both_first': sum(max(s.gold) < s.n_gold for s in both) / n,
    }