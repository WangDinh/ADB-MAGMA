# Results: MAGMA on MedMemoryBench (Qwen2.5-7B, no leakage)

Runs 2026-12-01. Shipped pipeline vs paper mode ([paper-mode.md](paper-mode.md)), both label-free.
Dataset notes: [datasets.md](datasets.md). LoCoMo counterpart: [results-qwen7b.md](results-qwen7b.md).

## Setup

| | |
|---|---|
| Data | `../MedMemoryBench/data/MedMemoryBench_EN`, clean dialogues (benchmark default, no noise), 20 personas, ~100 sessions / ~1,590 turns each, **1,986 questions** |
| Question types | EEM entity exact match (400), TLA temporal localization (400), SUA state update (200), MQ multiple choice (398), IG inference generation (397), MCD multi-hop clinical deduction (191) |
| Protocol | Benchmark's "independent" mode: questions attached to session 10, 20, …, 100 are asked with memory holding sessions ≤ that one. Memory is built once per persona; for each checkpoint (largest first) later-session nodes are deleted from graph, vector index and keyword index. Node contents never see later sessions; only edge choice (top-k neighbours, causal candidates) can differ from a true incremental build. |
| No leakage | category from the engine's router (`predict_category`), one answer per question, question type never used. Only format hint: the benchmark's own multiple-choice instruction when the question text itself lists lettered options. Gold read only by the scorers. |
| Model | Qwen2.5-7B-Instruct (vLLM, `--max-model-len 32768`) for building, answering and judging; MiniLM embeddings |
| Scoring | MedMemoryBench's own metrics (`../MedMemoryBench/metrics`: string_contain, option_match, llm_judge, llm_judge_mcd) via `scripts/score_medmemorybench.py`; also MAGMA's Evaluator judge (`--magma-judge`) |
| Code | `utils/load_medmemorybench.py`, `scripts/test_medmemorybench.py`, `scripts/score_medmemorybench.py` |

Deviations from the benchmark:
- **Judge temperature 0** (benchmark hard-codes 1.0, meant for gpt-5.1). At 1.0 Qwen-7B rejected "1 March 2024" vs gold
  "2024-03-01" although the judge prompt allows format differences. `--judge-temperature` restores it.
- The benchmark's own harness gives each method a **prompt chosen by the gold question type**; our runs don't, so
  numbers are stricter than and not directly comparable to its published baselines.

## Baseline results (2026-12-01) [V]

| Type | n | Shipped | Paper mode |
|---|---|---|---|
| EEM exact fact | 400 | 0.405 | **0.455** |
| TLA when | 400 | **0.142** | 0.090 |
| SUA latest state | 200 | 0.295 | 0.295 |
| MQ multiple choice | 398 | 0.392 | **0.435** |
| IG advice | 397 | 0.003 | 0.000 |
| MCD clinical reasoning | 191 | **0.042** | 0.005 |
| **Overall (micro)** | 1,986 | **0.223** | **0.227** |
| Overall (macro over types) | | 0.213 | 0.213 |

- Per question: paper wins 144, loses 144, ties 1,698 → **a tie**.
- MAGMA's own judge (more lenient, LoCoMo-style): shipped 0.542, paper 0.417.
- "Information not found" rate: shipped 4.4 %, **paper 44.9 %**. MedMemoryBench has no adversarial questions, so
  abstaining never scores; on LoCoMo the same habit won the adversarial category.
- Score by checkpoint (memory size 156 → 1,590 events) is flat around 0.17–0.27 for both — no clear degradation with
  memory size.
- 9 shipped answers (0 paper) failed because the prompt exceeded 32,768 tokens (see variant `_fit` below).
- Router: predicted category 4 (single-hop) for 1,493 / 1,986 questions, 1 for 307, 2 for 182, 3 for 4.

## Findings (2026-12-01)

1. **Overall tie (0.223 vs 0.227).** Paper mode is better at exact facts and multiple choice (+0.05, +0.04), shipped
   at dates (+0.05) and clinical reasoning (+0.04).
2. **Paper mode's temporal loss is abstention, not retrieval.** Typical: "When was it documented that the patient's
   GADA antibody was strongly positive?" → shipped "23 March 2024" (correct), paper "Information not found".
   Same pattern as LoCoMo, where the paper version's context contained *more* gold evidence than shipped's
   (notebook 01 §5) but its QA prompt makes the 7B model abstain.
3. **IG (20 % of questions) scores ~0 for both — an answer-format mismatch.** IG questions are a patient asking
   for advice ("Do I need to reduce my medication?"); gold is a personalised doctor reply. MAGMA's prompts ask for
   2–15 words and shipped's `extract_answer` keeps the first sentence, so answers are "Yes" or one clause.
   MCD (multi-step clinical explanation) suffers the same way. This caps both configs near 0.25 overall.

## Variants (run after the baseline; reported separately)

Answer-only re-runs on the cached graphs (`--answer-only`), so retrieval is identical to the baseline.

| Variant | Flags | Results |
|---|---|---|
| shipped `_fit` | `--redo-errors-from <baseline>`: re-answer only the 9 failed answers, trimming the context on overflow | `results/medmem_Qwen_Qwen2_5_7B_Instruct_fit/` |
| `_freeform_fit` (both configs) | `--free-form --fit-context`: one shared prompt for every question (short answer for facts, 2–5 sentence doctor reply when the patient asks for advice — decided by the model from the question text), no answer truncation | `results/medmem_Qwen_Qwen2_5_7B_Instruct[_paper]_freeform_fit/` |

### Results (2026-12-02) [V]

| Type | n | Shipped | Shipped `_fit` | Shipped free-form | Paper free-form |
|---|---|---|---|---|---|
| EEM exact fact | 400 | 0.405 | 0.405 | 0.477 | **0.562** |
| TLA when | 400 | 0.142 | 0.142 | 0.263 | **0.365** |
| SUA latest state | 200 | 0.295 | 0.290 | 0.370 | **0.475** |
| MQ multiple choice | 398 | 0.392 | 0.397 | 0.455 | **0.462** |
| IG advice | 397 | 0.003 | 0.003 | 0.141 | **0.184** |
| MCD clinical reasoning | 191 | 0.042 | 0.037 | 0.021 | 0.021 |
| **Overall (micro)** | 1,986 | 0.223 | 0.223 | 0.308 | **0.366** |
| Overall (macro) | | 0.213 | 0.212 | 0.288 | **0.345** |
| MAGMA judge | | 0.542 | 0.543 | 0.719 | **0.750** |
| "Not found" rate | | 4.4 % | 4.4 % | 0.1 % | 0.1 % |
| Avg answer length (words) | | 10.1 | 10.1 | 65.5 | 62.5 |

(Paper-mode baseline for reference: 0.227 overall, 44.9 % "not found".)

- **`_fit`:** the 9 failed answers re-answered (8 needed context trimming); no effect on the score (0.223).
- **Free-form helps both configs a lot** (+0.085 shipped, +0.139 paper) and not only on IG: every short-answer type
  also gains, because the prompt no longer pushes the model to abstain or truncate.
- **With the same answer prompt, paper mode is clearly better: 0.366 vs 0.308**, per question 259 wins / 140 losses /
  1,587 ties, ahead on every type except MCD (tie). This supports the LoCoMo finding that paper mode's retrieval is
  better and its baseline losses came from the answer prompt (abstention), not from the graph.
- **MCD stays ~0.02** for every variant — multi-step clinical deduction is beyond what these prompts + Qwen-7B
  manage; `llm_judge_mcd` is strict.
- Caveat: the free-form prompt was designed after seeing the baseline results, so it is a variant, not a replacement
  for the baseline numbers. Longer answers can also benefit the lenient MAGMA judge.

## Runtime

Both configs ran concurrently on one RTX 5090 sharing one vLLM server.

| | Build per persona (median) | Build total | Answering total |
|---|---|---|---|
| Shipped (LLM calls parallelised, linking unchanged) | 17.9 min | 5.7 h | 2.3 h |
| Paper mode (parallel extraction + causal inference) | 19.7 min | 6.6 h | 0.5 h |

Wall clock 14:40 → 22:56 (8.3 h) for both.

## Caveats

- The graph caches (then `medmem_cache_<model>[_paper]/`, now under `cache/`) were deleted on 2026-12-15; `--answer-only` reruns
  need a rebuild first (~8.3 h for both configs together). Result JSONs in `results/medmem_*` are kept.

- One run per config; Qwen-7B is both answerer and judge.
- Pruning approximates incremental building (see Protocol).
- Shipped build parallelises only the two per-turn LLM calls (`ParallelMemoryBuilder` in the driver); insertion and
  linking run unchanged and in order.
