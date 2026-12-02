"""Per-question retrieval record shared by the baselines and the DQN environment."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class QuestionState:
    # QASC question id
    question_id: str
    # question text, which is also the tf-idf query (no answer choices)
    question: str
    # top-N candidate sentences, best first
    sentences: list
    # tf-idf cosine score per candidate, non-increasing
    scores: list
    # indices into `sentences` that are gold facts -- rewards/eval ONLY, never state
    gold: frozenset
    # 0-based rank of fact1 and fact2 in the full pool (may be >= N) -- analysis only
    gold_ranks: tuple
    # candidates in the pool before truncating to N
    pool_size: int

    @property
    def max_depth(self):
        return len(self.sentences)

    @property
    def n_gold(self):
        # always 2 in QASC, even if a fact ranked below N
        return len(self.gold_ranks)


def build_question_state(row, distractors, vectorizer, max_depth=20, rng=None):
    # gold facts first, then distractors; golds tracked by position, not by text
    pool = [row.fact1, row.fact2, *distractors]
    rng = rng if rng is not None else np.random.default_rng(0)
    # shuffle so stable tie-breaking can't favor the golds
    order = rng.permutation(len(pool))
    pool = [pool[i] for i in order]
    gold_pos = [int(np.flatnonzero(order == j)[0]) for j in (0, 1)]

    # rank the whole pool so gold ranks beyond N are still known
    ranked = vectorizer.rank(row.question, pool)
    rank_of = {idx: r for r, (idx, _) in enumerate(ranked)}
    gold_ranks = tuple(rank_of[p] for p in gold_pos)
    top = ranked[:max_depth]

    return QuestionState(
        question_id=row.id,
        question=row.question,
        sentences=[pool[i] for i, _ in top],
        scores=[s for _, s in top],
        gold=frozenset(r for r in gold_ranks if r < max_depth),
        gold_ranks=gold_ranks,
        pool_size=len(pool),
    )