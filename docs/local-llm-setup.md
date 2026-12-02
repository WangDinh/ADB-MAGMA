# Running on a local LLM (vLLM)

Set up 2026-11-04. Goal: runnable without an OpenAI key; scores not expected to match the paper.

## Why no code change is needed

Every `OpenAI(...)` client in the repo is created without `base_url`, so the SDK reads
`OPENAI_BASE_URL` from the environment. `.env` (gitignored) contains:

```
OPENAI_BASE_URL=http://localhost:8000/v1
OPENAI_API_KEY=local
JUDGE_MODEL=Qwen/Qwen2.5-7B-Instruct
```

`JUDGE_MODEL` is read by `memory/llm_judge.py` (was hard-coded `gpt-4o-mini`).

## Server

`scripts/serve_local_llm.sh [hf-model]` → `vllm serve <model> --port 8000 --max-model-len 16384 --gpu-memory-utilization 0.6`

- Default model `Qwen/Qwen2.5-7B-Instruct` (~15 GB bf16, cached in `~/.cache/huggingface`).
- On the RTX 5090 (32 GB) it reserves ~19.4 GB (60 %). Lower `--gpu-memory-utilization` to share the GPU.
- Ready in ~1 min when cached. Check: `curl localhost:8000/v1/models`. Stop: kill the `vllm serve` process.
- vLLM enforces `response_format` (`json_schema`, `json_object`), so a small model can't emit broken JSON.

Pass the **same name** as `--model` to the eval scripts.

## Environment

- Conda env `magma`, Python 3.11, vLLM 0.33, torch 2.14+cu130. Jupyter kernel "Python (magma)".
- Missing optional metrics packages: `rouge_score`, `nltk`, `bert_score` (ROUGE / BLEU / METEOR / BERTScore disabled with a warning).
- Python 3.11: no same-quote nested f-strings (fixed one in `scripts/test_fixed_memory.py`).

## Don't use

- `backend='ollama'` in `utils/memory_layer.py` — `OllamaController` calls an undefined `completion` and
  silently returns empty JSON on any error.

## Smoke test (2026-11-04)

LoCoMo sample 0, 5 questions, Qwen2.5-7B as both answerer and judge: ran end to end,
F1 61 %, Judge 76 % (5 questions — meaningless as a score, only proves it runs).
Result: `results/Qwen_Qwen2_5_7B_Instruct/fixed_results_sample0.json`.
