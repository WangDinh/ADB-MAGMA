# Paper vs code — retrieval / query side (§3.3)

Entry point: `QueryEngine.query()` in `memory/query_engine.py` (≈ line 682).
Actual flow: `detect_query_type` → vector + keyword + scan lists → RRF → session boost →
`_adaptive_graph_traversal` → rerank (`_rerank_and_filter` or `_retrieve_multi_hop_evidence`) →
QA/session context expansion → `answer_formatter.format_context_for_qa`.

## Stage 1 — Intent router

| Paper | Code |
|---|---|
| Lightweight classifier, T_q ∈ {WHY, WHEN, ENTITY}; steers which edges are prioritized | `detect_query_intent()` (WHY/WHEN/ENTITY) exists but is **never called**. Real router is `detect_query_type()`: regex rules → `multi_hop, temporal, activity, entity, causal, location, open_domain, factual, general` |
| Temporal tagger resolves "last Friday" → hard time window | `extract_date_from_question`, `find_nodes_by_date_range`, `resolve_relative_temporal_reference` are **never called** from `query()` |

## Stage 2 — Anchor identification (Eq. 4)

- Paper: RRF over {vec, key, **time**}, k = 60.
- Code: RRF k = 60 over {vector (`trg.query`), `_keyword_search`, `_scan_all_nodes`}.
  `_scan_all_nodes` is just word-overlap counting over all nodes — a second lexical signal, **no time signal**.
- List sizes depend on query type (multi_hop 30/30/40, temporal 15/15/20, else 20/20/25).
- RRF score is rescaled `min(1, rrf*20)`, then events get a boost from matching SESSION nodes (not in paper).

## Stage 3 — Adaptive traversal (Eq. 5–6, Algorithm 1)

Paper: heuristic beam search, transition score `exp(λ1·w_Tqᵀ·1_r + λ2·sim(n_j, q))`, cumulative
score with decay γ, beam width, node budget.

Code has two implementations:

1. `_probabilistic_beam_search()` — docstring says "as per Algorithm 1". **Never called.** Also differs from the paper:
   no `exp`, no decay γ, λ1=0.6/λ2=0.4, attention weights hard-coded per WHY/WHEN/ENTITY.
2. `_adaptive_graph_traversal()` — **what actually runs**. BFS from the top 15 (30 for multi-hop) anchors:
   - node score = cosine(query, node) only — **no structural term**
   - prune if score < `similarity_threshold` or drop from parent > 0.15
   - `prefer_link_types` is a **hard filter** on which edges to follow, not a weight
   - neighbors pre-filtered by a keyword match, max 8–10 per node, ≤ 400 encodings
   - skipped entirely under the `basic_retrieval` ablation

## Hyperparameters (Table 6)

| Param | Paper | Code |
|---|---|---|
| RRF k | 60 | 60 ✅ |
| Vector top-K | 20 | 15–30 by query type |
| Drop threshold | 0.15 | 0.15 ✅ |
| Max depth | 5 | 4–5, **12** for multi_hop |
| Max nodes | 200 | 500 (constraints) / 800 (traversal) |
| Sim. threshold | 0.10–0.30 | 0.10–0.30 ✅ |
| w_entity / w_temporal / w_causal / w_phrase "in w_Tq" | 2.5–6 / 0.5–4 / 3–5 / 2.5–5 | Ranges match `get_adaptive_params()['scoring_weights']`, but these are **reranking feature weights** (keyword/entity/temporal/phrase/similarity), not edge-type weights. There is no `causal` key at all. |
| λ1 / λ2 | 1.0 / 0.3–0.7 | only in the unused beam search (0.6 / 0.4) |

## Stage 4 — Linearization (Eq. 7)

Paper: topological sort over causal edges for WHY, timestamp sort for WHEN, serialize as
`<t:τ> content <ref:id>`, salience-based token budget with "…3 intermediate events…" summaries.

Code (`AnswerFormatter.format_context_for_qa`, ≈ line 821): regex fact extraction grouped by entity/person
for multi-hop questions, plus session context. Not found: causal topological sort, `<t:>/<ref:>` tags,
brevity-code summarization. (Searched by grep; worth a closer read before claiming it's absent everywhere.)

## Other code-only behaviour

- `_expand_qa_context` / `_expand_session_context` add neighbouring Q&A turns and session nodes.
- `decompose_and_answer_multi_hop`, `_multi_stage_entity_retrieval` exist but are not called from `query()`.
