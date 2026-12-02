"""
Build the question to be used in the question state.
"""

import numpy as np
from utils import load_splits
from question_state import QuestionState
from tf_idf.tfidf import TfidfVectorizer
import pandas as pd

def fact_bank(train_df):
    """Return list of facts from train df"""
    facts = pd.concat([train_df["fact1"], train_df["fact2"]], ignore_index=True)
    return facts.drop_duplicates().tolist()

def sample_distractors(fact_bank, n_distractors=4, rng=None):

    if rng is None:
        rng = np.random.default_rng()

    banned = set(fact_bank)
    choices = [sentence for sentence in fact_bank if sentence not in banned]
    if n_distractors > len(choices):
        raise ValueError(f"Not enough distractors found. Need {n_distractors} but only {len(choices)} available.")

    return rng.choice(choices, size=n_distractors, replace=False).tolist()

def fit_retriever(train_df):
    vectorizer = TfidfVectorizer()
    vectorizer.fit(fact_bank(train_df))
    return vectorizer

def build_split(df, fact_bank, vectorizer, max_depth=20, rng=None, n_distractors=4):

    questions = []
    for _, row in df.iterrows():
        question = QuestionState.make_question(row, fact_bank, vectorizer, max_depth, rng)
        questions.append(question)
    return questions

def main():
    train_df, val_df, test_df = load_splits(val_fraction=0.1, seed=0)
    bank = fact_bank(train_df)
    vectorizer = fit_retriever(train_df)
    train_questions = build_split(train_df, bank, vectorizer)
    val_questions = build_split(val_df, bank, vectorizer)
    test_questions = build_split(test_df, bank, vectorizer)

if __name__ == "__main__":
    main()
    