"""
train.py

Fine-tunes CodeLlama-7B-Instruct on a text-to-SQL dataset using QLoRA
(4-bit quantization + Low-Rank Adaptation). Designed to run on a single
free-tier Colab GPU (T4 / 16GB VRAM) by keeping the base model quantized
and only training a small set of adapter weights.

Usage:
    python src/train.py --train_file data/train.jsonl --output_dir checkpoints/codellama-sql
"""

import argparse

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)

BASE_MODEL = "codellama/CodeLlama-7b-Instruct-hf"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for text-to-SQL")
    parser.add_argument("--train_file", type=str, default="data/train.jsonl")
    parser.add_argument("--eval_file", type=str, default="data/eval.jsonl")
    parser.add_argument("--output_dir", type=str, default="checkpoints/codellama-sql")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    return parser.parse_args()


def load_model_and_tokenizer():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)
    return model, tokenizer


def build_peft_model(model, args: argparse.Namespace):
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_config)
    peft_model.print_trainable_parameters()
    return peft_model


def tokenize_function(examples, tokenizer, max_seq_len: int):
    full_texts = [
        p + c + tokenizer.eos_token
        for p, c in zip(examples["prompt"], examples["completion"])
    ]
    return tokenizer(
        full_texts,
        truncation=True,
        max_length=max_seq_len,
        padding="max_length",
    )


def main() -> None:
    args = parse_args()

    print("Loading base model in 4-bit + tokenizer...")
    model, tokenizer = load_model_and_tokenizer()

    print("Wrapping model with LoRA adapters...")
    model = build_peft_model(model, args)

    print("Loading datasets...")
    train_dataset = load_dataset("json", data_files=args.train_file, split="train")
    eval_dataset = load_dataset("json", data_files=args.eval_file, split="train")

    train_dataset = train_dataset.map(
        lambda ex: tokenize_function(ex, tokenizer, args.max_seq_len),
        batched=True,
        remove_columns=["prompt", "completion"],
    )
    eval_dataset = eval_dataset.map(
        lambda ex: tokenize_function(ex, tokenizer, args.max_seq_len),
        batched=True,
        remove_columns=["prompt", "completion"],
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        bf16=True,
        logging_steps=20,
        evaluation_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    print("Starting training...")
    trainer.train()

    print(f"Saving LoRA adapter to {args.output_dir}")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
