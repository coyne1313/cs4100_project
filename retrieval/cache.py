"""Save/load cached QuestionState lists as one parquet file per split."""

import json
from pathlib import Path

import pandas as pd

from retrieval.question_state import QuestionState

# default cache folder (gitignored)
CACHE_DIR = Path(__file__).resolve().parents[1] / 'data' / 'cache'


def save_states(states, path):
    # one row per question; list columns stay lists in parquet
    rows = [{
        'question_id': s.question_id,
        'question': s.question,
        'sentences': list(s.sentences),
        'scores': list(s.scores),
        'gold': sorted(s.gold),
        'gold_ranks': list(s.gold_ranks),
        'pool_size': s.pool_size,
    } for s in states]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def load_states(path):
    df = pd.read_parquet(path)
    # parquet returns numpy arrays; convert back to plain python types
    return [QuestionState(
        question_id=r.question_id,
        question=r.question,
        sentences=[str(x) for x in r.sentences],
        scores=[float(x) for x in r.scores],
        gold=frozenset(int(x) for x in r.gold),
        gold_ranks=tuple(int(x) for x in r.gold_ranks),
        pool_size=int(r.pool_size),
    ) for r in df.itertuples()]


def load_split(split, cache_dir=CACHE_DIR):
    # e.g. load_split('train') -> list[QuestionState]
    return load_states(Path(cache_dir) / f'{split}.parquet')


def load_meta(cache_dir=CACHE_DIR):
    # settings the cache was built with
    return json.loads((Path(cache_dir) / 'meta.json').read_text())