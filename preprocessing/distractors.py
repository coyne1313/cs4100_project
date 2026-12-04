"""Distractor bank built from QASC facts, plus hard/random negative sampling."""

import hashlib
import numpy as np
from preprocessing.qasc_data import sentence_key

def build_sentence_bank(frames, cols=('fact1', 'fact2')):
    # every fact sentence across the given splits, deduped by key
    seen, bank = set(), []
    for df in frames:
        for col in cols:
            for sentence in df[col]:
                key = sentence_key(sentence)
                if key and key not in seen:
                    seen.add(key)
                    bank.append(sentence)
    return bank


def question_rng(seed, question_id):
    # per-question rng so a pool never depends on processing order
    digest = int(hashlib.md5(question_id.encode()).hexdigest()[:8], 16)
    return np.random.default_rng([seed, digest])


class DistractorSampler:
    """Samples n_hard question-similar and n_random bank sentences per question."""

    def __init__(self, bank, vectorizer, n_hard=8, n_random=40,
                 hard_window=100, max_gold_sim=0.8, seed=0):
        self.bank = list(bank)
        self.vectorizer = vectorizer
        self.n_hard, self.n_random = n_hard, n_random
        self.hard_window = min(hard_window, len(self.bank) - 1)
        self.max_gold_sim = max_gold_sim
        self.seed = seed
        # vectorize the bank once and reuse it for every question
        self.bank_vecs = vectorizer.transform(self.bank)
        self.keys = [sentence_key(s) for s in self.bank]

    def hard_candidates(self, questions, chunk=512):
        # top-`hard_window` bank indices by tf-idf similarity to each question
        q_vecs = self.vectorizer.transform(questions)
        out = []
        # chunked so the dense question x bank matrix stays small
        for start in range(0, q_vecs.shape[0], chunk):
            sims = (q_vecs[start:start + chunk] @ self.bank_vecs.T).toarray()
            out.extend(np.argpartition(-sims, self.hard_window, axis=1)[:, :self.hard_window])
        return out

    def _usable(self, idx, banned, gold_vecs):
        # drop the question's own facts / combined fact
        idx = np.array([i for i in idx if self.keys[i] not in banned], dtype=int)
        if idx.size == 0:
            return idx
        # drop near-paraphrases of a gold fact so they can't act as unlabeled golds
        gold_sim = (self.bank_vecs[idx] @ gold_vecs.T).toarray().max(axis=1)
        return idx[gold_sim < self.max_gold_sim]

    def sample(self, row, hard_idx):
        rng = question_rng(self.seed, row.id)
        banned = {sentence_key(row.fact1), sentence_key(row.fact2), sentence_key(row.combinedfact)}
        gold_vecs = self.vectorizer.transform([row.fact1, row.fact2])
        # hard negatives: random subset of the most question-similar bank sentences
        hard = rng.permutation(self._usable(hard_idx, banned, gold_vecs))[:self.n_hard]
        # random negatives: oversample the bank, filter, then trim
        drawn = rng.choice(len(self.bank), size=min(3 * self.n_random, len(self.bank)), replace=False)
        drawn = np.setdiff1d(drawn, hard)
        rand = rng.permutation(self._usable(drawn, banned, gold_vecs))[:self.n_random]
        return [self.bank[i] for i in np.concatenate([hard, rand]).astype(int)]