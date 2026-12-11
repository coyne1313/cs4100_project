"""Compare fixed-k/threshold/oracle, contextual bandits, optimal stopping (and the DQN, if present).

Every method is tuned on val for each step cost λ and reported once on test.
Run from the repo root (after retrieval.build_cache):  python -m experiments.compare_formulations
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bandits.context import context_matrix, reward_matrix
from bandits.learners import EpsilonGreedy, FullInfoRidge, LinUCB, run_online
from baselines.static_k import (fixed_k_depths, oracle_depths, threshold_depths,
                                tune_fixed_k, tune_threshold)
from evaluation.metrics import evaluate, recall_ceiling
from retrieval.cache import CACHE_DIR, load_split
from stopping.lsm import fit_lsm, path_features

RESULTS_DIR = Path(__file__).resolve().parents[1] / 'results'
STEP_COSTS = [0.05, 0.1, 0.2, 0.3]
# arms k = 0..20
N_ARMS = 21
# DQN hook: rows of (step_cost, question_id, depth) on test, written by the DQN trainer
DQN_DEPTHS = RESULTS_DIR / 'dqn_depths_test.csv'

# small validation grids per method
GRIDS = {'linucb': [0.1, 0.5, 1.0], 'egreedy': [0.05, 0.1, 0.2],
         'full_info': [0.1, 1.0, 10.0], 'lsm': [0.1, 1.0, 10.0]}

# validated categorical palette, fixed order; marker shape is the secondary encoding
STYLE = {
    'fixed-k': ('#257de0', 'o'), 'threshold': ('#f47230', 's'), 'oracle': ('#00b894', 'D'),
    'eps-greedy bandit': ('#f2a600', '^'), 'LinUCB bandit': ('#ee7fac', 'v'),
    'full-info bandit': ('#008a17', 'P'), 'optimal stopping (LSM)': ('#6a4ce2', 'X'),
    'DQN': ('#ec4647', '*'),
}
INK, GRID = '#666666', '#e7e7e7'


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, default=CACHE_DIR)
    p.add_argument('--out', type=Path, default=RESULTS_DIR)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def mean_return(states, depths, lam):
    return evaluate(states, depths, lam)['mean_return']


def pick(candidates, val, lam):
    # candidates: {param: (val_depths, model)}; keep the best mean return on val
    best = max(candidates, key=lambda p: mean_return(val, candidates[p][0], lam))
    return best, candidates[best][1]


def run_lambda(lam, train, val, test, X, F, args):
    rows = {}
    R_train = reward_matrix(train, lam)

    # static baselines (tuned on val)
    k = tune_fixed_k(val, lam, 20)
    tau = tune_threshold(val, lam)
    rows['fixed-k'] = (k, fixed_k_depths(test, k))
    rows['threshold'] = (round(tau, 4), threshold_depths(test, tau))
    rows['oracle'] = (None, oracle_depths(test))
    # hindsight reference: the single k that is best on test itself (val and test optima can differ)
    k_test = tune_fixed_k(test, lam, 20)
    rows['fixed-k (best on test, hindsight)'] = (k_test, fixed_k_depths(test, k_test))

    # contextual bandits: one-shot choice of k from the pre-retrieval context
    cands = {}
    for a in GRIDS['linucb']:
        m = LinUCB(N_ARMS, X['train'].shape[1], alpha=a)
        run_online(m, X['train'], R_train, args.epochs, args.seed)
        cands[a] = (m.predict(X['val']), m)
    a, m = pick(cands, val, lam)
    rows['LinUCB bandit'] = (a, m.predict(X['test']))

    cands = {}
    for e in GRIDS['egreedy']:
        m = EpsilonGreedy(N_ARMS, X['train'].shape[1], epsilon=e)
        run_online(m, X['train'], R_train, args.epochs, args.seed)
        cands[e] = (m.predict(X['val']), m)
    e, m = pick(cands, val, lam)
    rows['eps-greedy bandit'] = (e, m.predict(X['test']))
    egreedy_eps = e

    cands = {}
    for r in GRIDS['full_info']:
        m = FullInfoRidge(r).fit(X['train'], R_train)
        cands[r] = (m.predict(X['val']), m)
    r, m = pick(cands, val, lam)
    rows['full-info bandit'] = (r, m.predict(X['test']))

    # optimal stopping: sequential reveal, least-squares backward induction
    cands = {}
    for r in GRIDS['lsm']:
        m = fit_lsm(train, lam, reg=r)
        cands[r] = (m.stop_depths(F['val']), m)
    r, m = pick(cands, val, lam)
    rows['optimal stopping (LSM)'] = (r, m.stop_depths(F['test']))

    out = [{'step_cost': lam, 'method': name, 'param': param, **evaluate(test, depths, lam)}
           for name, (param, depths) in rows.items()]
    return out, {'alpha': a, 'eps': egreedy_eps}


def dqn_rows(test):
    # evaluate the DQN's saved test depths with the same metrics, if Seamus's file exists
    if not DQN_DEPTHS.exists():
        return []
    df = pd.read_csv(DQN_DEPTHS)
    order = {s.question_id: i for i, s in enumerate(test)}
    rows = []
    for lam, g in df.groupby('step_cost'):
        # every test question needs exactly one depth, or the DQN row would be wrong
        missing = set(order) - set(g.question_id)
        if missing or len(g) != len(test):
            raise ValueError(f'{DQN_DEPTHS.name}: λ={lam} needs one depth per test question '
                             f'({len(missing)} missing, {len(g)} rows)')
        depths = np.zeros(len(test), dtype=int)
        depths[[order[q] for q in g.question_id]] = g.depth.values
        rows.append({'step_cost': lam, 'method': 'DQN', 'param': None, **evaluate(test, depths, lam)})
    return rows


def learning_curves(train, lam, alpha, eps, args):
    # per-round reward on the training stream at one λ, plus the two reference levels
    X, R = context_matrix(train), reward_matrix(train, lam)
    curves = {
        'LinUCB bandit': run_online(LinUCB(N_ARMS, X.shape[1], alpha=alpha), X, R, args.epochs, args.seed),
        'eps-greedy bandit': run_online(EpsilonGreedy(N_ARMS, X.shape[1], epsilon=eps), X, R, args.epochs, args.seed),
    }
    best_arm = int(R.mean(axis=0).argmax())
    full_info = FullInfoRidge(1.0).fit(X, R)
    refs = {f'best fixed k={best_arm}': R[:, best_arm].mean(),
            'full-info bandit (in-sample)': R[np.arange(len(R)), full_info.predict(X)].mean()}
    return curves, refs


def style_axes(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#c2c2c2')
    ax.tick_params(colors=INK)


def plot_recall_depth(table, test, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    # fixed-k sweep as the reference curve
    sweep = [evaluate(test, fixed_k_depths(test, k)) for k in range(1, 21)]
    ax.plot([m['avg_depth'] for m in sweep], [m['full_recall'] for m in sweep],
            color=STYLE['fixed-k'][0], lw=2, label='fixed k (k = 1..20)')
    # each method: one point per λ, connected in λ order
    # hindsight row is a table-only reference; it already lies on the fixed-k curve
    for name, g in table[table.method.isin(STYLE) & (table.method != 'fixed-k')].groupby('method', sort=False):
        color, marker = STYLE[name]
        g = g.sort_values('step_cost')
        ax.plot(g.avg_depth, g.full_recall, color=color, marker=marker, ms=8, lw=1,
                markeredgecolor='white', markeredgewidth=1.5, label=name)
    ceiling = recall_ceiling(test)
    ax.axhline(ceiling, color=INK, lw=1, ls='--')
    ax.annotate(f'top-20 ceiling {ceiling:.2f}', (0.3, ceiling), xytext=(0, 4),
                textcoords='offset points', color=INK, fontsize=9)
    ax.set_title('Full evidence recall vs. average depth (test; points = λ 0.05 to 0.3)',
                 loc='left', color='#191919', fontsize=11)
    ax.set_xlabel('average retrieval depth (sentences)', color=INK)
    ax.set_ylabel('full recall', color=INK)
    ax.set_ylim(0, 0.7)
    style_axes(ax)
    ax.legend(frameon=False, loc='lower right', fontsize=9, labelcolor='#191919')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_learning(curves, refs, lam, path, window=3000):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name, rewards in curves.items():
        # moving average over `window` rounds
        avg = np.convolve(rewards, np.ones(window) / window, mode='valid')
        ax.plot(np.arange(window, len(rewards) + 1), avg, lw=2, color=STYLE[name][0], label=name)
    for (name, level), ls in zip(refs.items(), ('--', ':')):
        ax.axhline(level, color=INK, lw=1.2, ls=ls, label=name)
    ax.set_title(f'Bandit learning curves on the training stream (λ = {lam}, {window}-round average)',
                 loc='left', color='#191919', fontsize=11)
    ax.set_xlabel('round (one question per round)', color=INK)
    ax.set_ylabel('mean reward per question', color=INK)
    style_axes(ax)
    ax.legend(frameon=False, loc='lower right', fontsize=9, labelcolor='#191919')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    splits = {name: load_split(name, args.cache) for name in ('train', 'val', 'test')}
    train, val, test = splits['train'], splits['val'], splits['test']
    # bandit contexts and stopping paths are computed once and reused for every λ
    X = {name: context_matrix(s) for name, s in splits.items()}
    F = {name: path_features(s) for name, s in splits.items() if name != 'train'}

    rows, chosen = [], {}
    for lam in STEP_COSTS:
        r, chosen[lam] = run_lambda(lam, train, val, test, X, F, args)
        rows += r
    rows += dqn_rows(test)
    table = pd.DataFrame(rows)

    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / 'formulations_test.csv', index=False)
    plot_recall_depth(table, test, args.out / 'formulations_recall_vs_depth.png')
    lam = 0.1
    curves, refs = learning_curves(train, lam, chosen[lam]['alpha'], chosen[lam]['eps'], args)
    plot_learning(curves, refs, lam, args.out / 'bandit_learning.png')

    pd.set_option('display.width', 160)
    cols = ['step_cost', 'method', 'param', 'full_recall', 'partial_recall', 'avg_depth', 'precision', 'mean_return']
    print(table[cols].round(3).to_string(index=False))
    print(f'\nresults written to {args.out}')


if __name__ == '__main__':
    main()