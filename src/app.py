"""
app.py

FastAPI endpoint that serves the fine-tuned CodeLlama-7B text-to-SQL model.
Accepts a natural-language question + database schema and returns a
generated SQL query.

Run locally:
    uvicorn src.app:app --host 0.0.0.0 --port 8000

Then:
    curl -X POST http://localhost:8000/generate-sql \
      -H "Content-Type: application/json" \
      -d '{
            "question": "How many employees are in the Sales department?",
            "schema": "CREATE TABLE employees (id INT, name TEXT, department TEXT)"
          }'
"""

import time

import torch
from fastapi import FastAPI, HTTPException
from peft import PeftModel
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE_MODEL = "codellama/CodeLlama-7b-Instruct-hf"
ADAPTER_DIR = "checkpoints/codellama-sql"

PROMPT_TEMPLATE = """### Task
Convert the following question into a SQL query, given the database schema.

### Database Schema
{schema}

### Question
{question}

### SQL
"""

app = FastAPI(
    title="LLM-Powered SQL Query Generator",
    description="Natural language to SQL using a QLoRA fine-tuned CodeLlama-7B",
    version="1.0.0",
)

_model = None
_tokenizer = None


class SQLRequest(BaseModel):
    question: str
    schema: str


class SQLResponse(BaseModel):
    sql: str
    latency_ms: float


@app.on_event("startup")
def load_model() -> None:
    global _model, _tokenizer

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    _tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb_config, device_map="auto"
    )
    _model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    _model.eval()


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok", "model_loaded": _model is not None}


@app.post("/generate-sql", response_model=SQLResponse)
def generate_sql(request: SQLRequest) -> SQLResponse:
    if _model is None or _tokenizer is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet")

    prompt = PROMPT_TEMPLATE.format(schema=request.schema.strip(), question=request.question.strip())

    start = time.perf_counter()
    inputs = _tokenizer(prompt, return_tensors="pt").to(_model.device)
    with torch.no_grad():
        output_ids = _model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            pad_token_id=_tokenizer.eos_token_id,
        )
    generated = _tokenizer.decode(
        output_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )
    sql = generated.strip().split("\n\n")[0].strip()
    latency_ms = (time.perf_counter() - start) * 1000

    return SQLResponse(sql=sql, latency_ms=round(latency_ms, 2))
