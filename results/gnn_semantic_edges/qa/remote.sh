#!/bin/bash
# On the rented machine, in the folder with prompts.jsonl.gz, judge.json, gnn_qa_run.py.  bash remote.sh [LIMIT]
set -e; cd "$(dirname "$0")"
[ -f prompts.jsonl ] || gunzip -k prompts.jsonl.gz
[ -d venv ] || { python3 -m venv venv; ./venv/bin/pip install -q vllm==0.33.0; }
if ! curl -s localhost:8000/v1/models | grep -q Qwen; then
  nohup ./venv/bin/vllm serve Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28 --port 8000 --host 127.0.0.1 \
    --max-model-len 16384 --gpu-memory-utilization 0.9 --max-num-seqs 32 > vllm.log 2>&1 &
  V=$!; until curl -s localhost:8000/v1/models | grep -q Qwen; do kill -0 $V || { tail -20 vllm.log; exit 1; }; sleep 5; done
fi
python3 gnn_qa_run.py run --prompts prompts.jsonl --judge judge.json --out answers.jsonl ${1:+--limit $1}
