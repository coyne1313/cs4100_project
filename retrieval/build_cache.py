"""Build per-question pools, rank them with TF-IDF, and cache each split.

Run from the repo root:  python -m retrieval.build_cache
"""

import argparse
import json
from pathlib import Path

import numpy as np

from preprocessing.distractors import DistractorSampler, build_sentence_bank, question_rng
from preprocessing.qasc_data import load_splits
from retrieval.cache import CACHE_DIR, save_states
from retrieval.question_state import build_question_state
from retrieval.tfidf import TfidfVectorizer


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=CACHE_DIR)
    p.add_argument('--max-depth', type=int, default=20)
    p.add_argument('--n-hard', type=int, default=8)
    p.add_argument('--n-random', type=int, default=40)
    p.add_argument('--hard-window', type=int, default=100)
    p.add_argument('--max-gold-sim', type=float, default=0.8)
    p.add_argument('--val-fraction', type=float, default=0.1)
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def summarize(name, states):
    # quick sanity stats: how hard the pools are for tf-idf
    ranks = np.array([s.gold_ranks for s in states])
    both = np.mean([len(s.gold) == s.n_gold for s in states])
    top1 = np.mean(ranks.min(axis=1) == 0)
    print(f'{name:>5}: {len(states):5d} questions | both golds in top-N {both:.3f} | '
          f'a gold at rank 1 {top1:.3f} | median gold rank {np.median(ranks) + 1:.0f}')


def main():
    args = parse_args()
    splits = load_splits(val_fraction=args.val_fraction, seed=args.seed)

    # distractor bank and IDF come from train facts only, so val/test text never leaks in
    bank = build_sentence_bank([splits['train']])
    vectorizer = TfidfVectorizer().fit(bank)
    sampler = DistractorSampler(bank, vectorizer, n_hard=args.n_hard, n_random=args.n_random,
                                hard_window=args.hard_window, max_gold_sim=args.max_gold_sim,
                                seed=args.seed)
    print(f'bank: {len(bank)} unique sentences')

    for name, df in splits.items():
        hard = sampler.hard_candidates(df.question.tolist())
        states = [
            build_question_state(row, sampler.sample(row, h), vectorizer,
                                 max_depth=args.max_depth, rng=question_rng(args.seed + 1, row.id))
            for row, h in zip(df.itertuples(index=False), hard)
        ]
        save_states(states, args.out / f'{name}.parquet')
        summarize(name, states)

    # record settings so every consumer knows what the cache contains
    meta = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    meta.update(bank_size=len(bank), bank_source='train fact1/fact2', query='question text only')
    (args.out / 'meta.json').write_text(json.dumps(meta, indent=2))
    print(f'cache written to {args.out}')


if __name__ == '__main__':
    main()