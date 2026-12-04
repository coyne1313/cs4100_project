"""QASC retrieval: TF-IDF ranking, per-question records, and the on-disk cache."""

from retrieval.tfidf import TfidfVectorizer, make_query, normalize_text

__all__ = ['TfidfVectorizer', 'make_query', 'normalize_text']