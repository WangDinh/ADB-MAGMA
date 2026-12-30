# Paper mode (`--paper-mode`)

Added 2026-11-25. A paper-faithful re-implementation of MAGMA, so we can test whether the method as
*described* beats the code as *shipped*, using the same local model (we have no OpenAI key).
Code: `memory/paper_mode.py`. The shipped pipeline is untouched; paper mode is opt-in.

```bash
python scripts/test_fixed_memory.py --paper-mode --sample 0 --max-questions 20 \
  --category-to-test 1,2,3,4,5 --model Qwen/Qwen2.5-7B-Instruct
```

`--paper-mode` implies `--no-gold-category` and `--best-of-n 1`. Graph cache: `./cache/locomo_<model>_paper/`,
results: `results/<model>_paper/`.

## What it implements

| Paper | Paper mode |
|---|---|
| Event node ⟨c, τ, v, A⟩ (Eq. 3) | one App. C.1 extraction call per turn (`MemoryBuilder.extract_event`, run 8-way parallel); τ = session date (+ turn index in seconds, for ordering only) |
| Fast path (Alg. 2) | node + temporal `PRECEDES` chain + vector index + keyword index; **no** second LLM call (shipped code makes two) |
| Semantic graph | undirected `SIMILAR_TO` when cos > θ_sim |
| Entity graph | `NodeType.ENTITY` nodes, event → entity `REFERS_TO` edges |
| Slow path (Alg. 3) | for each event: earlier events in its 2-hop TEMPORAL/SEMANTIC neighborhood → LLM (JSON schema) returns causes + confidence → `CAUSAL LEADS_TO` if confidence > δ |
| Router (Stage 1) | `detect_query_intent` → WHY / WHEN / ENTITY |
| Anchors (Eq. 4) | RRF (k=60) over vector top-20, keyword-index top-20, time-window top-20 (`TemporalParser.extract_time_constraints`) |
| Beam search (Eq. 5–6, Alg. 1) | transition `exp(λ1·w_Tq[edge] + λ2·cos(v, q))`, `score_v = score_u·γ + s_uv`, beam width, depth, visit budget; walks through entity nodes to the events that mention the entity |
| Linearization (Eq. 7) | WHY: Kahn topological sort over causal edges (ties by time); WHEN/ENTITY: chronological. Lines `<t:date> [speaker]: text (Facts: …) <ref:dia_id>` |
| Salience budgeting | top `full_nodes` by Eq. 5 salience are serialized in full, the rest collapse to `...N intermediate events...` |
| QA prompt (App. C.2) | verbatim structure; dynamic instruction picked by the engine's router (`predict_category`), never the gold label |

## Choices the paper leaves open (`PAPER_PARAMS`)

| Param | Value | Why |
|---|---|---|
| θ_sim (semantic edge) | 0.6, ≤ 5 edges/event | MiniLM cosine for clearly related turns; keeps the graph sparse |
| δ (causal confidence) | 0.6 | |
| causal candidates | 8 nearest earlier events | bounds the prompt |
| anchors | top 10 of RRF | |
| beam width | 10 | |
| neighbors per expansion | 15 | caps hubs (e.g. speaker-name entities) |
| max depth / budget | 5 / 200 | Table 6 |
| λ1 / λ2 | 1.0 / 0.5 | Table 6 (λ2 range 0.3–0.7) |
| γ (decay) | 0.8 | not given |
| w_Tq | WHY {CAUSAL .7, TEMPORAL .2, SEM .05, ENT .05}; WHEN {TEMPORAL .7, others .1}; ENTITY {ENTITY .6, SEM .3, others .05} | from the authors' own unused `_probabilistic_beam_search`. Table 6's 2.5–6 values are reranking weights in the code and would make `exp` blow up |
| anchor initial score | `exp(λ1·max(w_Tq) + λ2·sim)` | anchors count as reached via the preferred edge |
| full_nodes | 15 | same as the shipped code's default top-k |

## Bug found while testing (fixed)

Ranking the final context by Alg. 1's **cumulative** score (`score_u·γ + s_uv`) favors deep nodes over anchors
(the sum grows with depth), which pushed the evidence out: judge 13 % on a 12-question test. §3.3 says budgeting
uses the Eq. 5 score S(n_j|n_i,q), so salience = the transition score that admitted the node. After the fix: 73 %.
The cumulative score still steers the beam.

## Caveats

- Session times from LoCoMo aren't parsed by `TemporalParser.parse_session_timestamp` (date only), so `<t:>` shows dates.
- Adversarial (cat 5) questions get no special handling — the paper relies on the "Information not found" rule.
- Scoring (judge, F1, BLEU) is the shipped `Evaluator` for every run, so runs are comparable to each other, not to the paper.
- Parallel extraction/causal calls change build time vs. the shipped sequential builder; don't compare build times.

## Comparison runs (2026-11-25 to 11-26, finished)

All: Qwen2.5-7B-Instruct (answers + judge), all 10 conversations, all 5 categories (1,986 questions).

| Run | Flags | Log | Results |
|---|---|---|---|
| A — shipped, as released | (defaults: best-of-3 judge-vs-gold, gold category) | `logs/full_eval_qwen7b.log` | `results/Qwen_Qwen2_5_7B_Instruct/` |
| B — shipped, no leakage | `--no-gold-category --best-of-n 1` (reuses A's graph cache) | `logs/full_eval_qwen7b_nogold_bo1.log` | `results/Qwen_Qwen2_5_7B_Instruct_nogold_bo1/` |
| C — paper mode | `--paper-mode` | `logs/full_eval_qwen7b_paper.log` | `results/Qwen_Qwen2_5_7B_Instruct_paper/` |

B vs C = shipped vs paper under the same no-leak protocol. A vs B = how much the leakage adds.
B ran after A via `scripts/run_after.sh`. All three finished 2026-11-26.

Results: [results-qwen7b.md](results-qwen7b.md); interactive: `notebooks/02_compare_results.ipynb`.

Router check (from the notebook): `predict_category` agrees with the gold category on 45 % of all questions (58.5 % excluding adversarial, which it can never predict). Multi-hop and single-hop are often confused with each other, so B and C get the "wrong" category instructions fairly often — that is part of what "no gold labels" costs.
