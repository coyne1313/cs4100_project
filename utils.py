"""
Project utilty functions.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset


def load_qasc_data(split: str) -> pd.DataFrame:
    """
    Load the QASC dataset via huggingface
    """

    splits = {'train': 'data/train-00000-of-00001.parquet', 'test': 'data/test-00000-of-00001.parquet', 'validation': 'data/validation-00000-of-00001.parquet'}

    df = pd.read_parquet("hf://datasets/allenai/qasc/" + splits[split])
    return df

def load_splits(val_fraction: 0.1, seed=0):
    """ Returns train, validation, and test splits of the QASC dataset"""

    labeled = load_qasc_data("train").sample(frac=1, random_state=seed)
    n_val = int(round(len(labeled)) * val_fraction)
    val = labeled.iloc[:n_val].reset_index(drop=True)
    train = labeled.iloc[n_val:].reset_index(drop=True)
    test = load_qasc_data("validation").reset_index(drop=True)
    return train, val, test

