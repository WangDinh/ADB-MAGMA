# Paper vs code — evaluation setup

See also [eval-leakage.md](eval-leakage.md) for the gold-label issues.

## LLM judge (App. C.3)

| Paper | Code (`memory/llm_judge.py`, `ACCURACY_PROMPT`) |
|---|---|
| 6-level rubric 0.0–1.0 | ✅ same levels, different wording |
| Temporal flexibility | ✅ |
| **Adversarial rule**: gold "Unanswerable" → candidate must abstain, any hallucination = 0.0 | ❌ not in the prompt |
| Output `{"score", "reasoning"}` | only `score` is read |
| gpt-4o-mini, temperature 0 | temperature 0 ✅; model now from `JUDGE_MODEL` env (default `gpt-4o-mini`) |

Category 5 (adversarial) is excluded by default anyway (`--category-to-test 1,2,3,4`).

## Ablations (Table 4)

| Paper | Code flag (`--ablation`) | Notes |
|---|---|---|
| w/o Adaptive Policy | `flat_graph` (?) or `basic_retrieval` | `flat_graph` = fixed params, no preferred link types; `basic_retrieval` = no traversal at all |
| w/o Causal Links | `no_causal` | causal edges here are heuristic (see memory-construction note) |
| w/o Temporal Backbone | `no_temporal` | |
| w/o Entity Links | — | **no flag**; would need to drop `SAME_ENTITY` edges |

`ablation_config` is read in `QueryEngine.query()`; flags only affect traversal, the graph is still built fully.

## What matches the paper

- Backbone `gpt-4o-mini`, temperature 0 for answers and judge.
- Embeddings: `all-MiniLM-L6-v2` (384-d) default, `text-embedding-3-small` optional.
- Metrics: F1, BLEU-1, LLM judge (plus exact-match "accuracy").
- LoCoMo category counts: 841 / 446 / 321 / 282 / 96 = 1,986 (Table 7) — identical to `data/locomo10.json`.
- QA prompt: "Information not found" fallback, per-category instructions (but chosen by gold label).
