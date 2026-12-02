# Paper vs code — memory construction / write side (§3.2, §3.4)

Entry point used by the LoCoMo eval: `MemoryBuilder.build_memory(sample)` in `memory/memory_builder.py`
(≈ line 947). For each turn: `extract_event()` (LLM) → `trg.add_event()` (LLM again) → then
`batch_create_links()` adds heuristic edges.

## Node representation (Eq. 3)

Paper: event node `⟨content, timestamp, embedding, attributes⟩`.
Code: `EventNode` in `memory/graph_db.py` — matches (`content_narrative`, `timestamp`,
`embedding_vector`, `attributes`). Also `EpisodeNode`, `SessionNode`, `NodeType.NARRATIVE` (only used in
the unused `consolidate_narrative_nodes`). **`NodeType.ENTITY` is never instantiated.**

## Edge types

| Graph | Paper | Code (what `build_memory` actually creates) |
|---|---|---|
| Temporal | strict chain τ_i < τ_j | ✅ `create_temporal_links` + `trg._create_temporal_links`; also `create_temporal_proximity_links` (≤ 24 h) |
| Semantic | undirected, cos(v_i, v_j) > θ_sim | ✅-ish: `create_semantic_links` (top-k similar), plus `CONTEXT_NEIGHBOR` links to ±3 turns (typed SEMANTIC, distance-weighted) |
| Causal | LLM-inferred in the slow path, S(n_j \| n_i, q) > δ | ❌ **rules only**: alternating speakers → `RESPONSE_TO`; question then reply → `ANSWERED_BY` (`create_causal_links`, `detect_qa_links`) |
| Entity | event → **entity node** edges | ❌ event ↔ event edges typed **SEMANTIC** with `sub_type='SAME_ENTITY'` (`create_entity_links`). `LinkType.ENTITY` is only created in the unused slow path. |

Consequence: the `no_causal` ablation removes speaker-alternation / Q→A edges, not LLM-inferred causality.

## Fast path / slow path (Algorithms 2–3)

| Paper | Code |
|---|---|
| Fast path: segmentation, vector index, temporal edge — **no LLM** | `add_event` calls the LLM (`_extract_event`), and `extract_event` in the builder calls it before that → **2 LLM calls per turn**, synchronous |
| Slow path: background worker dequeues, takes 2-hop neighborhood, LLM infers causal + entity edges | `TemporalResonanceGraphMemory.slow_path_consolidation()` and `_get_neighborhood(hops=2)` implement this, but are **never called**. `add_event` enqueues ids that nobody dequeues. `_async_causal_inference` only runs if `enable_async=True`; `MemoryBuilder` passes `False`. |

## Extraction prompt (App. C.1)

Paper schema: entities, topic, relationships, semantic_facts, dates_mentioned, summary.
Code (`MemoryBuilder.extract_event`, ≈ line 160): same six fields **plus** `activities` and
`context_keywords`; prompt includes previous/next turn as context. Called with `response_format=text`
and parsed manually (strips ```json fences), 3 retries.
`trg._extract_event` uses a second, different schema (`content_narrative`, `entities`, `keywords`,
`emotion`) with JSON-schema enforcement.

## Ideas

- Cheapest real "slow path": call `trg.slow_path_consolidation()` once after `build_memory` (synchronous, but uses the existing code).
- Entity graph per paper: create `NodeType.ENTITY` nodes and `REFERS_TO` / `MENTIONED_IN` links (the enums already exist).
