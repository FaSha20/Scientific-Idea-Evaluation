from utils import *
from datasets import load_dataset
from collections import Counter
import pandas as pd

# Load OpenReview dataset from Hugging Face
dataset = load_dataset("sumukshashidhar-archive/openreview_raw", split="train")
dataset = dataset.remove_columns([col for col in dataset.column_names if col not in ["forum_id","forum_title","forum_authors","forum_abstract","forum_keywords","forum_url","year","note_text"]])
dataset = dataset.to_pandas()
print(len(dataset))
print(type(dataset))
print(dataset.head())

# rel = find_related_works(['Offline model-based optimization', 'black-box optimization', 'learning to rank', 'learning to optimize'],3, dataset)
# print(rel)

# Load streamed version
# dataset = load_dataset("sumukshashidhar-archive/openreview_raw", split="train", streaming=True)

# Grab just a few items
# sample = list(islice(dataset, 100))

# Example usage
# for paper in sample[:25]:
#     print(paper['forum_title'])
