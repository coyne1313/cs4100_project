"""Load, clean, and split QASC straight from the Hugging Face hub."""

import re
import pandas as pd
from retrieval.tfidf import normalize_text

# official split files on the hub (read at runtime, never stored in the repo)
HF_ROOT = 'hf://datasets/allenai/qasc/'
HF_FILES = {
    'train': 'data/train-00000-of-00001.parquet',
    'validation': 'data/validation-00000-of-00001.parquet',
    'test': 'data/test-00000-of-00001.parquet',
}

# text columns the pipeline uses
TEXT_COLS = ['question', 'fact1', 'fact2', 'combinedfact']


def sentence_key(text):
    # case/punctuation-insensitive key for spotting duplicate sentences
    return re.sub(r'[^a-z0-9]+', ' ', str(text).lower()).strip()


def load_qasc_data(split):
    # one official split as a DataFrame
    return pd.read_parquet(HF_ROOT + HF_FILES[split])


def clean_frame(df):
    # keep only what retrieval and evaluation need
    df = df[['id', *TEXT_COLS]].copy()
    # same normalizer the ranker uses, so all text tokenizes alike
    for col in TEXT_COLS:
        df[col] = df[col].map(normalize_text)
    # need a question and two non-empty, distinct gold facts
    keep = (df.question != '') & (df.fact1 != '') & (df.fact2 != '')
    keep &= df.fact1.map(sentence_key) != df.fact2.map(sentence_key)
    return df[keep].drop_duplicates('id').reset_index(drop=True)


def load_splits(val_fraction=0.1, seed=0):
    # official test lacks facts: official train -> train/val, official validation -> test
    labeled = clean_frame(load_qasc_data('train')).sample(frac=1, random_state=seed)
    n_val = int(round(len(labeled) * val_fraction))
    val = labeled.iloc[:n_val].reset_index(drop=True)
    train = labeled.iloc[n_val:].reset_index(drop=True)
    test = clean_frame(load_qasc_data('validation'))
    return {'train': train, 'val': val, 'test': test}