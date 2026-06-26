"""
evaluate.py

Evaluates the fine-tuned model's execution accuracy: for each eval example,
generate a SQL query, run it against a SQLite version of the schema, and
compare the result set to the result set of the ground-truth query.

This mirrors how Spider-style execution accuracy is typically computed,
scaled down to run against lightweight in-memory SQLite databases built
from each example's CREATE TABLE statements.

Usage:
    python src/evaluate.py --adapter_dir checkpoints/codellama-sql --eval_file data/eval.jsonl
"""

import argparse
import json
import sqlite3

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE_MODEL = "codellama/CodeLlama-7b-Instruct-hf"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate text-to-SQL execution accuracy")
    parser.add_argument("--adapter_dir", type=str, default="checkpoints/codellama-sql")
    parser.add_argument("--eval_file", type=str, default="data/eval.jsonl")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None, help="Optionally cap number of examples for a quick check")
    return parser.parse_args()


def load_model(adapter_dir: str):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb_config, device_map="auto"
    )
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()
    return model, tokenizer


def generate_sql(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = tokenizer.decode(
        output_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )
    # Stop at first newline-delimited block; model may continue with extra text
    return generated.strip().split("\n\n")[0].strip()


def build_sqlite_db(create_statements: str) -> sqlite3.Connection:
    """Build an in-memory SQLite DB from the schema's CREATE TABLE statements."""
    conn = sqlite3.connect(":memory:")
    cursor = conn.cursor()
    for statement in create_statements.split(";"):
        statement = statement.strip()
        if statement:
            try:
                cursor.execute(statement)
            except sqlite3.Error:
                # Some Spider-derived schemas use dialect features SQLite
                # doesn't support; skip those tables rather than crash the run.
                continue
    conn.commit()
    return conn


def run_query(conn: sqlite3.Connection, query: str):
    try:
        cursor = conn.cursor()
        cursor.execute(query)
        return set(map(tuple, cursor.fetchall()))
    except sqlite3.Error:
        return None


def main() -> None:
    args = parse_args()

    print("Loading fine-tuned model...")
    model, tokenizer = load_model(args.adapter_dir)

    with open(args.eval_file) as f:
        examples = [json.loads(line) for line in f]

    if args.limit:
        examples = examples[: args.limit]

    correct = 0
    total = 0

    for i, example in enumerate(examples):
        prompt = example["prompt"]
        gold_sql = example["completion"]

        # Schema text was embedded in the prompt; pull it back out for replay.
        schema_text = prompt.split("### Database Schema\n")[1].split("\n\n### Question")[0]

        predicted_sql = generate_sql(model, tokenizer, prompt, args.max_new_tokens)

        conn = build_sqlite_db(schema_text)
        gold_result = run_query(conn, gold_sql)
        pred_result = run_query(conn, predicted_sql)
        conn.close()

        total += 1
        if gold_result is not None and gold_result == pred_result:
            correct += 1

        if (i + 1) % 50 == 0:
            print(f"[{i + 1}/{len(examples)}] running accuracy: {correct / total:.3f}")

    print(f"\nFinal execution accuracy: {correct}/{total} = {correct / total:.3f}")


if __name__ == "__main__":
    main()
