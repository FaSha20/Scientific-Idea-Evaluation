from datasets import load_dataset

# Load the DeepReviewer-13K dataset
dataset = load_dataset("WestlakeNLP/DeepReviewer-13K")

# dataset = load_dataset("json", data_files={
#     "train": "/home/fshahhosseini/deepReview/Review5k/train.jsonl",
#     "test": "/home/fshahhosseini/deepReview/Review5k/test.jsonl"
# })
# # dataset = load_dataset("databricks/databricks-dolly-15k")

print(dataset["test"].features)
for i in range(1):
    print(dataset["test"][i])