'''
QASC: Question Answer Classification

QASC is a dataset that contains questions and answers.
'''

import pandas as pd

splits = {'train': 'data/train-00000-of-00001.parquet', 'test': 'data/test-00000-of-00001.parquet', 'validation': 'data/validation-00000-of-00001.parquet'}
df = pd.read_parquet("hf://datasets/allenai/qasc/" + splits["train"])

#df.head(15).to_csv("eda/qasc_head.csv", index=False)