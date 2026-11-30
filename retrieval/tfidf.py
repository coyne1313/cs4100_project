"""TF-IDF vectorizer for ranking candidate sentences against a question.

The project proposal's retrieval step is a scikit-learn TF-IDF ranker: each
episode's query is the question text (optionally plus its answer choices),
and the candidates are that question's sentence pool. Cosine similarity in
the shared TF-IDF space is the relevance score. Gold supporting facts are
just more strings in the pool; this module never sees labels.

Taken from logreg/features.py:
    normalize_text   NFKC, curly quotes/dashes folded to ASCII, zero-width
                     characters dropped, whitespace collapsed. The logreg
                     cleaner also rewrote homoglyphs and turned newlines
                     into a token; those were AI-text attack signals.
    TfidfBlock       a sklearn TfidfVectorizer that fits a vocabulary, then
                     transforms any later texts with that vocabulary frozen.
                     fit(..., vocab_texts) is the same hook: extra unlabeled
                     documents can widen the vocabulary and the IDF stats
                     without being returned as rows.

Taken from the logreg "words" block, then adjusted for retrieval:
    ngram_range (1, 2) and sublinear_tf stay.
    lowercase defaults to True. Logreg left case intact because casing was
    a classification feature; for matching a question to a sentence it is not.
    min_df defaults to 1. Logreg used 3 on thousands of documents. A
    per-question pool is small, and min_df=3 would drop the rare science
    terms that actually connect a question to a fact.
    token_pattern is sklearn's default (tokens of two or more characters).
    Logreg kept one-letter words ("I", "a") on purpose for style features.

Character n-grams, the style block, and the GPT-2 block stay in logreg.

AI Disclosure: Docstrings/comments AI generated. make_query() function AI generated.
"""

import re
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer as _SkTfidf
from sklearn.metrics.pairwise import cosine_similarity


# curly quotes and long dashes fold to ASCII so both spellings of a word match
PUNCT_MAP = str.maketrans({'’': "'", '‘': "'", '“': '"', '”': '"', '—': '-', '–': '-'})

_ZERO_WIDTH = dict.fromkeys(map(ord, ['​', '‌', '‍', '⁠', '﻿']), None)

# word + word-pair counts. Callers can override any sklearn TfidfVectorizer arg.
_DEFAULTS = dict(
    ngram_range=(1, 2),
    min_df=1,
    sublinear_tf=True,
    lowercase=True,
)


def normalize_text(text):
    """Light cleaner shared by queries and candidates, so both sides tokenize alike."""
    text = unicodedata.normalize('NFKC', '' if text is None else str(text))
    text = text.translate(PUNCT_MAP).translate(_ZERO_WIDTH)
    return re.sub(r'\s+', ' ', text).strip()


def make_query(question, choices=()):
    """Question text, with answer choices appended when the caller supplies them.

    The proposal queries with the question alone, or with its eight choices
    added. Choices are extra text, not labels.
    """
    parts = [question, *(choices or ())]
    return ' '.join(str(p) for p in parts if p)


class TfidfVectorizer:
    """Fit a vocabulary on documents, then score or rank other documents against a query.

    Relevance is cosine similarity. With sklearn's default L2 normalization
    that is the dot product of the query row and each document row. Ties keep
    the original document order.

    Two ways to fit, matching the two pools in the proposal:

        vec.fit(pool)                     IDF estimated on this question's pool
        vec.fit(pool, background)         IDF estimated on the pool plus extra
                                          unlabeled sentences; rank() still
                                          only scores `pool`
    """

    def __init__(self, **tfidf_args):
        self.tfidf_args = {**_DEFAULTS, **tfidf_args}
        self.vec = None

    def fit(self, documents, vocab_texts=()):
        """Learn the vocabulary. vocab_texts affect IDF only; they are not rows."""
        corpus = [normalize_text(t) for t in (*documents, *vocab_texts)]
        self.vec = _SkTfidf(**self.tfidf_args)
        self.vec.fit(corpus)
        return self

    def transform(self, texts):
        self._check_fitted()
        return self.vec.transform([normalize_text(t) for t in texts])

    def fit_transform(self, documents, vocab_texts=()):
        self.fit(documents, vocab_texts)
        return self.transform(documents)

    def scores(self, query, documents):
        """One relevance score per document, in the same order as `documents`."""
        self._check_fitted()
        if len(documents) == 0:
            return np.zeros(0, dtype=float)
        query_vec = self.transform([query])
        doc_vecs = self.transform(documents)
        return cosine_similarity(query_vec, doc_vecs).ravel()

    def rank(self, query, documents, top_k=None):
        """(index, score) pairs, highest score first.

        top_k is the proposal's retrieval depth N (20 is the suggested maximum).
        None returns every document.
        """
        relevance = self.scores(query, documents)
        order = np.argsort(-relevance, kind='mergesort')
        if top_k is not None:
            order = order[:max(int(top_k), 0)]
        return [(int(i), float(relevance[i])) for i in order]

    def _check_fitted(self):
        if self.vec is None:
            raise RuntimeError('call fit() before transform(), scores(), or rank()')
