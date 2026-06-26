"""
prepare_data.py

Downloads and formats a text-to-SQL dataset (b-mc2/sql-create-context, a
Spider/WikiSQL-derived dataset on Hugging Face) into the instruction format
expected by CodeLlama-7B fine-tuning.

Each training example becomes a prompt of the form:

    ### Task
    Convert the following question into a SQL query, given the database schema.

    ### Database Schema
    <CREATE TABLE statements>

    ### Question
    <natural language question>

    ### SQL
    <ground truth SQL query>
"""

import json
import os
import random

from datasets import load_dataset

RAW_DATASET = "b-mc2/sql-create-context"
OUTPUT_DIR = "data"
TRAIN_FILE = os.path.join(OUTPUT_DIR, "train.jsonl")
EVAL_FILE = os.path.join(OUTPUT_DIR, "eval.jsonl")

PROMPT_TEMPLATE = """### Task
Convert the following question into a SQL query, given the database schema.

### Database Schema
{schema}

### Question
{question}

### SQL
"""


def format_example(example: dict) -> dict:
    """Turn one raw dataset row into a prompt/completion pair."""
    prompt = PROMPT_TEMPLATE.format(
        schema=example["context"].strip(),
        question=example["question"].strip(),
    )
    completion = example["answer"].strip()
    return {"prompt": prompt, "completion": completion}


def main(sample_size: int = 8000, eval_size: int = 500, seed: int = 42) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Loading raw dataset: {RAW_DATASET}")
    dataset = load_dataset(RAW_DATASET, split="train")

    random.seed(seed)
    indices = list(range(len(dataset)))
    random.shuffle(indices)

    total_needed = sample_size + eval_size
    if total_needed > len(indices):
        raise ValueError(
            f"Requested {total_needed} examples but dataset only has {len(indices)}."
        )

    train_indices = indices[:sample_size]
    eval_indices = indices[sample_size : sample_size + eval_size]

    print(f"Writing {len(train_indices)} training examples to {TRAIN_FILE}")
    with open(TRAIN_FILE, "w") as f:
        for i in train_indices:
            f.write(json.dumps(format_example(dataset[i])) + "\n")

    print(f"Writing {len(eval_indices)} eval examples to {EVAL_FILE}")
    with open(EVAL_FILE, "w") as f:
        for i in eval_indices:
            f.write(json.dumps(format_example(dataset[i])) + "\n")

    print("Done.")


if __name__ == "__main__":
    main()
