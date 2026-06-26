# LLM-Powered SQL Query Generator

Fine-tunes **CodeLlama-7B** with **QLoRA** to translate natural-language questions into SQL queries, given a database schema. Deployed as a **FastAPI** endpoint for real-time inference.

## Why this project

Most people querying a database need to know SQL. This project closes that gap — a non-technical user types a question in plain English, and the model returns an executable SQL query for their schema, with no manual query-writing required.

## Architecture

```
Natural language question + DB schema
            │
            ▼
   Prompt template (schema-aware)
            │
            ▼
  CodeLlama-7B-Instruct (4-bit, QLoRA adapter)
            │
            ▼
      Generated SQL query
            │
            ▼
   FastAPI endpoint (JSON in/out)
```

## Key results

- Fine-tuned CodeLlama-7B using **QLoRA** (4-bit quantization) on a text-to-SQL dataset derived from Spider/WikiSQL-style examples
- Evaluated using **execution accuracy**: generated SQL is run against an in-memory SQLite database and compared against the ground-truth query's result set, not just exact string match
- Served via a FastAPI endpoint with sub-second inference latency on a single GPU

> Note: exact accuracy numbers depend on training data size and epochs used — run `src/evaluate.py` after training to reproduce metrics on your own setup.

## Project structure

```
llm-sql-query-generator/
├── src/
│   ├── prepare_data.py   # Downloads & formats the text-to-SQL dataset
│   ├── train.py          # QLoRA fine-tuning of CodeLlama-7B
│   ├── evaluate.py       # Execution-accuracy evaluation against SQLite
│   └── app.py            # FastAPI inference endpoint
├── notebooks/
│   └── run_pipeline.ipynb  # One-click Colab walkthrough (T4 GPU)
├── data/                  # Generated train/eval JSONL files (gitignored)
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/llm-sql-query-generator.git
cd llm-sql-query-generator
pip install -r requirements.txt
```

## Usage

### 1. Prepare the dataset

```bash
python src/prepare_data.py
```

### 2. Fine-tune with QLoRA

```bash
python src/train.py --epochs 3 --batch_size 4
```

Designed to run on a single consumer/Colab GPU (e.g. T4, 16GB VRAM) thanks to 4-bit quantization.

### 3. Evaluate execution accuracy

```bash
python src/evaluate.py --limit 200
```

### 4. Serve the model via FastAPI

```bash
uvicorn src.app:app --host 0.0.0.0 --port 8000
```

Then query it:

```bash
curl -X POST http://localhost:8000/generate-sql \
  -H "Content-Type: application/json" \
  -d '{
        "question": "How many employees are in the Sales department?",
        "schema": "CREATE TABLE employees (id INT, name TEXT, department TEXT)"
      }'
```

Response:

```json
{
  "sql": "SELECT COUNT(*) FROM employees WHERE department = 'Sales'",
  "latency_ms": 410.32
}
```

## Tech stack

Python · PyTorch · Hugging Face Transformers · PEFT (QLoRA) · bitsandbytes · FastAPI · SQLite

## Future improvements

- Add a lightweight web UI (Streamlit) on top of the FastAPI endpoint
- Expand to multi-turn conversational query refinement
- Add support for additional SQL dialects (PostgreSQL, MySQL syntax variants)
