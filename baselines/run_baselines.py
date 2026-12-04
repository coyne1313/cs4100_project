"""Evaluate fixed-k, threshold, and oracle baselines on the cached splits.

Run from the repo root (after retrieval.build_cache):  python -m baselines.run_baselines
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from baselines.static_k import (fixed_k_depths, oracle_depths, tau_grid, threshold_depths,
                                tune_fixed_k, tune_threshold)
from evaluation.metrics import evaluate, recall_ceiling
from retrieval.cache import CACHE_DIR, load_split

RESULTS_DIR = Path(__file__).resolve().parents[1] / 'results'

# step costs λ from the proposal's sweep (0.05 to 0.3)
STEP_COSTS = [0.05, 0.1, 0.2, 0.3]

# categorical slots 1-3 (validated palette), plus secondary ink for reference lines
COLORS = {'fixed-k': '#257de0', 'threshold': '#f47230', 'oracle': '#00b894'}
INK, GRID = '#666666', '#e7e7e7'


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, default=CACHE_DIR)
    p.add_argument('--out', type=Path, default=RESULTS_DIR)
    p.add_argument('--tune-split', default='val')
    p.add_argument('--eval-split', default='test')
    return p.parse_args()


def sweep_curves(states):
    # untuned sweeps: every fixed k, every threshold cutoff, and the oracle point
    n = max(s.max_depth for s in states)
    fixed = pd.DataFrame([{'k': k, **evaluate(states, fixed_k_depths(states, k))}
                          for k in range(1, n + 1)])
    thresh = pd.DataFrame([{'tau': t, **evaluate(states, threshold_depths(states, t))}
                           for t in tau_grid(states)])
    oracle = evaluate(states, oracle_depths(states))
    return fixed, thresh, oracle


def tuned_table(tune, test):
    # per λ: pick k* and τ* by mean return on the tuning split, report on the eval split
    n = max(s.max_depth for s in tune)
    rows = []
    for lam in STEP_COSTS:
        k = tune_fixed_k(tune, lam, n)
        tau = tune_threshold(tune, lam)
        rows.append({'step_cost': lam, 'method': 'fixed-k', 'param': k,
                     **evaluate(test, fixed_k_depths(test, k), lam)})
        rows.append({'step_cost': lam, 'method': 'threshold', 'param': round(tau, 4),
                     **evaluate(test, threshold_depths(test, tau), lam)})
        rows.append({'step_cost': lam, 'method': 'oracle', 'param': None,
                     **evaluate(test, oracle_depths(test), lam)})
    return pd.DataFrame(rows)


def plot_curves(fixed, thresh, oracle, ceiling, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for ax, metric, title in [(axes[0], 'full_recall', 'Full evidence recall'),
                              (axes[1], 'partial_recall', 'Partial evidence recall')]:
        ax.plot(fixed.avg_depth, fixed[metric], color=COLORS['fixed-k'], lw=2,
                marker='o', ms=4, label='fixed k')
        t = thresh.sort_values('avg_depth')
        ax.plot(t.avg_depth, t[metric], color=COLORS['threshold'], lw=2,
                marker='s', ms=4, label='score threshold')
        ax.plot(oracle['avg_depth'], oracle[metric], color=COLORS['oracle'], marker='D',
                ms=9, ls='none', markeredgecolor='white', markeredgewidth=2, label='oracle')
        # direct labels so identity isn't color-alone
        ax.annotate('oracle', (oracle['avg_depth'], oracle[metric]), xytext=(8, -4),
                    textcoords='offset points', color='#191919', fontsize=9)
        last = fixed.iloc[-1]
        ax.annotate(f"fixed k={int(last.k)}", (last.avg_depth, last[metric]), xytext=(-10, -14),
                    textcoords='offset points', ha='right', color='#191919', fontsize=9)
        if metric == 'full_recall':
            # max achievable: both golds inside the top-N
            ax.axhline(ceiling, color=INK, lw=1, ls='--')
            ax.annotate(f'top-N ceiling {ceiling:.2f}', (0.3, ceiling), xytext=(0, 4),
                        textcoords='offset points', color=INK, fontsize=9)
        ax.set_title(title, loc='left', color='#191919', fontsize=11)
        ax.set_xlabel('average retrieval depth (sentences)', color=INK)
        ax.set_ylim(0, 1.02)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color('#c2c2c2')
        ax.tick_params(colors=INK)
    axes[0].set_ylabel('recall', color=INK)
    axes[1].legend(frameon=False, loc='lower right', labelcolor='#191919')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    tune = load_split(args.tune_split, args.cache)
    test = load_split(args.eval_split, args.cache)
    args.out.mkdir(parents=True, exist_ok=True)

    # recall/depth curves on the eval split
    fixed, thresh, oracle = sweep_curves(test)
    fixed.to_csv(args.out / 'fixed_k_curve.csv', index=False)
    thresh.to_csv(args.out / 'threshold_curve.csv', index=False)
    ceiling = recall_ceiling(test)
    plot_curves(fixed, thresh, oracle, ceiling, args.out / 'recall_vs_depth.png')

    # λ-tuned operating points (the DQN comparison table)
    table = tuned_table(tune, test)
    table.to_csv(args.out / 'tuned_baselines.csv', index=False)

    pd.set_option('display.width', 140)
    print(f'{args.eval_split}: {len(test)} questions | top-N full-recall ceiling {ceiling:.3f}\n')
    print('fixed-k sweep:')
    print(fixed.round(3).to_string(index=False))
    print(f'\ntuned on {args.tune_split}, evaluated on {args.eval_split}:')
    print(table.round(3).to_string(index=False))
    print(f'\nresults written to {args.out}')


if __name__ == '__main__':
    main()