# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

MAGMA (Multi-Graph based Agentic Memory Architecture, ACL 2026) is a research codebase for long-term conversational memory. Conversations are turned into event nodes linked by temporal, semantic, causal, and entity relations; questions are answered by graph traversal + vector/keyword retrieval + LLM. Evaluated on LoCoMo and LongMemEval. Internally the code still uses the older name "TRG" (Temporal Resonance Graph) — `TemporalResonanceGraphMemory`, `trg_memory.py`, `TRGSystem` — and the repo was formerly "MAMGA"/"trg-memory".

## Setup and commands

There is no build, lint, or test suite (pytest is listed in requirements but no pytest tests exist; `test_*.py` are evaluation scripts that call the LLM).

```bash
pip install -r requirements.txt
cp .env.example .env        # set OPENAI_API_KEY (required for answer generation, causal inference, LLM judge)

# LoCoMo evaluation (data/locomo10.json is committed)
python scripts/test_fixed_memory.py --sample 0 --model gpt-4o-mini --max-questions 10 --category-to-test 1,2,3,4,5
python scripts/test_fixed_memory.py --sample 0 1 2 --rebuild          # --rebuild ignores the cache
python scripts/test_fixed_memory.py --score-only --input-results <results.json>   # re-score without re-running
python scripts/test_fixed_memory.py --ablation no_causal              # basic_retrieval | no_causal | no_temporal | flat_graph

# LongMemEval (full dataset must be downloaded to data/longmemeval_s_cleaned.json; see README)
python scripts/test_longmemeval_chunked.py --dataset examples/longmemeval_sample.json --max-questions 5

# Small CLI wrapper (build / query / test modes)
python main.py --mode test --input examples/locomo_sample.json
```

**Local model (no OpenAI key):** `.env` sets `OPENAI_BASE_URL` to a local vLLM server started with `scripts/serve_local_llm.sh [hf-model]` (conda env `magma`); pass the same name as `--model`, e.g. `Qwen/Qwen2.5-7B-Instruct`. Details: `docs/local-llm-setup.md`. Python 3.11, so avoid same-quote nested f-strings.

**Eval caveat:** the default LoCoMo run leaks gold labels (best-of-3 picks via the judge against the gold answer; the gold `qa.category` chooses prompts/top-k). Use `--best-of-n 1 --no-gold-category` for fair numbers. Details: `docs/eval-leakage.md`.

**Paper mode:** `--paper-mode` runs `memory/paper_mode.py`, a paper-faithful re-implementation (four graphs incl. entity nodes, LLM slow-path causal edges, RRF with a time signal, Alg. 1 beam search, Eq. 7 linearization, App. C.2 prompt; no gold labels). Design choices and comparison runs: `docs/paper-mode.md`.

Long runs (`launch-run` skill): start the vLLM server first and check it answers; LLM failures show up as
`ERROR:` answer strings, not crashes, so count them after a run; built memory is cached per sample, so a rerun skips
finished builds (`--answer-only` reuses caches); stop the server afterwards (`kill $(pgrep -f "vllm serve")` as its own
command). One-unit check: `--sample 0 --max-questions 5`.

To run a "single test", use `--sample N` and `--max-questions K` (and `--category-to-test`) on the eval scripts. LoCoMo categories: 1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop, 5 adversarial. Built memory is cached (`--cache-dir`, all under `cache/`: `cache/locomo_<model>[_paper]/`, `cache/medmem_<model>[_paper]/`, `cache/main/` for `main.py`); stale cache is a common cause of confusing results after changing the builder — use `--rebuild`.

Scripts live in `scripts/` but must be run from the repo root (they add the repo root to `sys.path`; default paths like `data/…`, `cache/` and `results/<model>/` are relative to the cwd). `paper/` holds the paper PDF. `scripts/setup.sh` is stale (creates a venv); the `magma` conda env is used instead.

## Architecture

Pipeline: **dataset loader → MemoryBuilder → TemporalResonanceGraphMemory (GraphDB + VectorDB) → QueryEngine → AnswerFormatter → Evaluator**. The eval scripts (`scripts/test_fixed_memory.py`, `scripts/test_longmemeval_chunked.py`) wire these together themselves; `main.py`'s `TRGSystem` is a lighter wiring of the same components. Both add the repo root to `sys.path` rather than being installed as a package.

- `memory/graph_db.py` — `GraphDBInterface` with a `NetworkXGraphDB` implementation; defines `EventNode`, `Link`, and the enums `NodeType`, `LinkType`, `LinkSubType`, `LinkStatus`, plus `TraversalConstraints`. The multiple "graphs" are one graph with typed edges, filtered by link type during traversal.
- `memory/vector_db.py` — `VectorDBInterface` with `FAISSVectorDB` / `NumpyVectorDB`, `create_vector_db`, and `VectorEncoder` (MiniLM default, or OpenAI embeddings).
- `memory/trg_memory.py` — `TemporalResonanceGraphMemory`: owns the graph + vector DBs, event extraction, node/link insertion, and memory evolution.
- `memory/memory_builder.py` — turns conversation turns (or episodes from `episode_segmenter.py`) into nodes and links; uses `keyword_enrichment.py` and `temporal_parser.py`; LLM-inferred causal links.
- `memory/query_engine.py` (largest file, ~2k lines) — query-type detection and adaptive parameters, keyword + vector search with RRF fusion, probabilistic beam search / adaptive graph traversal, reranking, multi-hop decomposition, temporal resolution. `ablation_config` toggles components here for the ablation runs.
- `memory/answer_formatter.py` — builds prompts/context from retrieved nodes and generates answers (per-category/format handling); `best_of_n_selector.py` runs N generations and picks one (`llm_judge`, `voting`, `f1`; default best-of-3).
- `memory/evaluator.py`, `llm_judge.py`, `longmemeval_evaluator.py` — EM / F1 / BLEU / LLM-judge scoring.
- `memory/test_harness.py` — shared harness used by `main.py`.
- `utils/memory_layer.py` — `LLMController` (OpenAI backend) used throughout; `utils/load_dataset.py` (LoCoMo) and `utils/load_longmemeval.py` are the dataset loaders.

Code that touches LLMs imports `LLMController` in try/except and degrades to a "fallback mode" without `OPENAI_API_KEY`, so missing-key failures can look like silently poor retrieval/answers rather than errors.

## Docs: topic map

Detailed notes live in `docs/`, one topic per file (the agents' memory bank; `project-docs` skill). A doc not listed
here is invisible to the next session: add a line when you add a file. Key takeaway from the paper comparison: several
described mechanisms (intent-weighted beam search, LLM causal edges, entity nodes, slow-path consolidation, structured
linearization) are dead code or absent — check those notes before assuming code matches the paper.

| Doc | Holds | Read when |
|---|---|---|
| `docs/plan.md` | **Plan**: goal, where we stand, decisions, next steps, open questions (2026-12-15) | Any work here; start here |
| `docs/eval-leakage.md` | How gold answers / gold categories leak into the default LoCoMo eval | Running or reporting any LoCoMo eval |
| `docs/paper-vs-code-retrieval.md` | Query side vs paper: router, RRF anchors, beam search, hyperparameters, linearization | Touching `query_engine.py` |
| `docs/paper-vs-code-memory-construction.md` | Write side vs paper: causal/entity edges, fast/slow path, extraction prompt | Touching the builder / graph |
| `docs/paper-vs-code-evaluation.md` | Judge prompt, ablations, settings that do match the paper | Comparing to paper numbers |
| `docs/paper-mode.md` | `--paper-mode` design choices and comparison runs | Changing or running paper mode |
| `docs/results-qwen7b.md` | Full LoCoMo results (shipped with/without leak vs paper mode), next-step ideas | Any LoCoMo follow-up |
| `docs/results-medmemorybench.md` | MedMemoryBench results: baselines, `_fit`, free-form variants | Any MedMemoryBench follow-up |
| `docs/gnn-semantic-edges.md` | GCN/GAT on paper mode: semantic-edge test (2026-12-16), thorough test with MLP control (2026-12-30), results | GNN / semantic-edge work |
| `docs/local-llm-setup.md` | Running on a local vLLM model | Starting the LLM server |
| `docs/running-evals.md` | Eval commands, flags, runtime estimates | Launching runs (`launch-run` skill) |
| `docs/datasets.md` | LoCoMo, LongMemEval, the `../MedMemoryBench` clone | Loading data |

Notebooks: `notebooks/01_explore_repo.ipynb` (walkthrough of the algorithm, paper vs code, evidence-recall check),
`notebooks/02_compare_results.ipynb` (LoCoMo results). Python for scripts/notebooks: `~/miniforge3/envs/magma/bin/python`.
