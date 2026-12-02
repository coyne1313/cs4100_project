"""
Question data class setup for TF IDF and Q-Learning models.
"""

import pandas as pd
from dataclasses import dataclass
from tf_idf.tfidf import *

@dataclass
class QuestionState:
    """
    Question state data class for TF IDF and Q-Learning models.

    question_id: unique identifier for the question
    query: the query string for the question
    candidate_answers: list of candidate answers for the question
    scores: list of scores for the candidate answers
    gold: set of gold indices for fact1 and fact2 (0, 1, 2)
    """
    question_id: str
    query: str
    candidate_answers: list[str]
    scores: list[float]
    gold: set[int]

    @staticmethod
    def make_question(row, distractors, vectorizer, max_depth=20, rng=None):
        facts = [row['fact1'], row['fact2']]
        pool = facts + list(distractors)
        if rng is not None:
            rng.shuffle(pool)

        query = make_query(row.question, row.choices['text'])
        ranked = vectorizer.rank(query, pool, top_k=max_depth)

        candidate_answers = [pool[i] for i, _ in ranked]
        scores = [score for _, score in ranked]
        gold = {i for i, sentence in enumerate(candidate_answers) if sentence in facts}

        return QuestionState(row['id'], query, candidate_answers, scores, gold)

    