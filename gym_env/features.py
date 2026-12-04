"""Fixed-length state vector from the proposal (Section 2.3). Never reads gold labels."""

import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

FEATURE_NAMES = [
    'depth',            # t / N
    'last_score',       # score of the latest retrieved sentence
    'next_score',       # score of the next candidate
    'score_drop',       # last_score - next_score
    'cum_score',        # sum of retrieved scores
    'max_score',        # best retrieved score so far
    'overlap',          # share of question content words covered by the retrieved set
    'question_length',  # question content words / 20
]
N_FEATURES = len(FEATURE_NAMES)

# same token rule as sklearn's default (2+ word characters)
_TOKEN = re.compile(r'(?u)\b\w\w+\b')


def content_words(text):
    # lowercase tokens minus stop words, as a set
    return {w for w in _TOKEN.findall(text.lower()) if w not in ENGLISH_STOP_WORDS}


def state_features(scores, t, max_depth, q_words, covered):
    # scores: candidate scores; t: sentences retrieved so far; covered: question words seen so far
    n = len(scores)
    last = scores[t - 1] if t > 0 else 0.0
    nxt = scores[t] if t < n else 0.0
    return np.array([
        t / max_depth,
        last,
        nxt,
        last - nxt if t > 0 else 0.0,
        float(np.sum(scores[:t])),
        scores[0] if t > 0 else 0.0,
        len(covered) / len(q_words) if q_words else 0.0,
        len(q_words) / 20.0,
    ], dtype=np.float32)