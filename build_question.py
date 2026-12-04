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

def sample_distractors(fact_bank, facts, n_distractors=50, rng=None):
    """n fact strings from the bank, excluding this question's own facts."""
    if rng is None:
        rng = np.random.default_rng()

    banned = set(facts)
    choices = [sentence for sentence in fact_bank if sentence not in banned]
    if n_distractors > len(choices):
        raise ValueError(f"Not enough distractors found. Need {n_distractors} but only {len(choices)} available.")

    return rng.choice(choices, size=n_distractors, replace=False).tolist()

def fit_retriever(train_df):
    vectorizer = TfidfVectorizer()
    vectorizer.fit(fact_bank(train_df))
    return vectorizer

def build_split(df, fact_bank, vectorizer, max_depth=20, rng=None, n_distractors=50):
    if rng is None:
        rng = np.random.default_rng()

    questions = []
    for _, row in df.iterrows():
        facts = [row["fact1"], row["fact2"]]
        distractors = sample_distractors(fact_bank, facts, n_distractors, rng)
        question = QuestionState.make_question(row, distractors, vectorizer, max_depth, rng)
        questions.append(question)
    return questions

def main():
    from eval import fixed_k_recall, gold_answers

    train_df, val_df, test_df = load_splits(val_fraction=0.1, seed=0)
    bank = fact_bank(train_df)
    vectorizer = fit_retriever(train_df)
    rng = np.random.default_rng(0)
    train_questions = build_split(train_df, bank, vectorizer, rng=rng)
    val_questions = build_split(val_df, bank, vectorizer, rng=rng)
    test_questions = build_split(test_df, bank, vectorizer, rng=rng)

    print(f"questions: train {len(train_questions)}  val {len(val_questions)}  test {len(test_questions)}")
    print("val gold placement", gold_answers(val_questions))
    print("val fixed-k full recall")
    for k in range(1, 21):
        print(f"  k={k:<2}  {fixed_k_recall(val_questions, k):.3f}")

if __name__ == "__main__":
    main()
    