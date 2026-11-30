"""QASC retrieval. TF-IDF ranking lives in tfidf.py."""

from retrieval.tfidf import TfidfVectorizer, make_query, normalize_text

__all__ = ['TfidfVectorizer', 'make_query', 'normalize_text']
