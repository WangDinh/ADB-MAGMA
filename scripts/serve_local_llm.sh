#!/bin/bash
# Serve a local model with an OpenAI-compatible API on :8000 for use via OPENAI_BASE_URL (see .env).
# Usage: ./serve_local_llm.sh [model]   then pass the same name as --model to the eval scripts.
MODEL=${1:-Qwen/Qwen2.5-7B-Instruct}
exec vllm serve "$MODEL" --port 8000 --max-model-len 16384 --gpu-memory-utilization 0.6
