# GNN-learned semantic edges (GCN / GAT) for paper mode

Code: `memory/gnn_edges.py` (model, training, edge rebuild), `scripts/gnn_semantic_edges.py` (train + 3-stage eval).
Caches: `cache/locomo_Qwen_Qwen2_5_7B_Instruct_paper/sample<N>/` (rebuilt 2026-12-16 with `scripts/build_locomo_cache.py`).

## Idea

Paper mode's SEMANTIC view links two events when MiniLM cosine > 0.6, at most 5 per event
(`PaperMemoryBuilder._create_semantic_edges`). It is the only view built from one similarity number, so it misses
links and adds wrong ones. Replace it by **link prediction**: a GNN (GCN or GAT) reads a wide candidate graph (each
event's 20 nearest events by cosine, plus the TEMPORAL, CAUSAL and entity co-mention edges already in the graph),
produces new node embeddings, scores event pairs, and the top-scoring pairs become the new SEMANTIC edges (same
total number of edges as the original view, so density is unchanged). Everything else stays as is: the other three
views, anchors (RRF), beam search (Alg. 1) with raw MiniLM similarity, linearization, prompt.

Supervision (LoCoMo evidence labels, non-adversarial questions only):
- **pair loss**: two turns that are evidence for the same question are a positive pair; random pairs from the same
  conversation are negatives.
- **question loss**: a question's MiniLM embedding (through a learned linear map) should score its evidence turns
  above the other turns of the conversation (InfoNCE).

## GCN/GAT vs cosine edges (2026-12-16, rule fixed before any result)

**Question and decision.** Do GNN-learned semantic edges make paper-mode MAGMA answer better than its cosine edges?
If GAT or GCN passes, it becomes a paper-mode option and is tried on MedMemoryBench next; if neither passes, report
that the semantic view is not the bottleneck and drop the idea.

**Data.** LoCoMo, split by conversation so no test evidence is seen in training: train 0–5 (885 questions),
validation 6 (150; early stopping and nothing else), **test 7, 8, 9 (505 questions, categories 1–4)**. Adversarial
questions are left out (no evidence turns). Same cached graphs for every arm.

**Arms.** (A) paper mode with its cosine SEMANTIC edges, (B) GCN edges, (C) GAT edges. GNN settings fixed now:
2 layers, hidden 256, output 384, residual to the MiniLM input, 20 candidate neighbours, Adam lr 1e-3, weight decay
1e-4, up to 200 epochs with early stopping on validation pair AUC (patience 20), seed 0.

**Answering and judging (all arms).** Qwen2.5-7B-Instruct, temperature 0, one answer per question, the router's
predicted category (no gold labels), the same fixed free-form prompt `LOCOMO_FREEFORM_PROMPT` in
`scripts/gnn_semantic_edges.py` (short answer; resolve relative dates with the `<t:>` stamps; reasonable inferences
allowed; "Information not found" only if nothing relevant), scored by the shipped `Evaluator` LLM judge (Qwen-7B).

**Deciding metric and threshold.** LLM-judge score on the 505 test questions, paired by question against arm A.
An arm **passes** if its mean judge score is at least **+0.02** above A **and** the 95 % paired bootstrap interval
(10,000 resamples over questions) of the difference is above 0. GCN and GAT are judged separately.

**Reported, not deciding.** Stage 1, edge quality on the test conversations: AUC of co-evidence pairs vs random pairs,
and the share of co-evidence pairs that are direct SEMANTIC edges, for cosine / GCN / GAT. Stage 2, evidence recall:
share of gold evidence turns among the context's full-text lines (`<ref:...>`), per arm.

**Settings note (2026-12-16, after the CPU proxy check below, before any test result):** two GNN settings changed,
because the proxy showed the first version selected edges differently from the cosine rule, not because of any
QA result: (1) **edge selection** = each event's top 5 pairs by GNN score, trimmed to the original edge count (the
cosine rule's per-node cap), instead of the global top-N; (2) **hard negatives**: half the training negatives are drawn
from the cosine top-20 candidate pool. Everything else in this rule is unchanged.

**Zero-change check.** Arm A run through the new script must give the same contexts as `PaperQueryEngine` on the
untouched cache (identical context strings for every test question).

## Proxy check: raw turns, CPU only (2026-12-16) [V]; not the pre-set test

Why: the GPU crashed twice (Xid 79, "fallen off the bus"), so the paper-mode caches could not be built. This check
needs no LLM: one node per raw LoCoMo turn (`speaker: text`, MiniLM), TEMPORAL chain + cosine top-20 candidates as
input edges, no CAUSAL / ENTITY views. Stage 1 only. Same split (train 0-5, val 6, test 7-9), seeds 0-2.
`CUDA_VISIBLE_DEVICES= python scripts/gnn_semantic_edges.py proxy --seeds 0 1 2 [...]` -> `results/gnn_semantic_edges/proxy_stage1*.json`.
Training takes 5-20 s per model on 8 CPU threads.

| Scores | Edge selection (same edge count, 5,609 on 7-9) | AUC co-evidence vs random pairs | Co-evidence pairs linked |
|---|---|---|---|
| cosine | cosine rule (> 0.6, max 5 / node) | 0.650 | 0.128 |
| cosine | global top-N | 0.650 | 0.044 |
| GCN | global top-N (first version) | 0.698 ± 0.005 | 0.055 ± 0.005 |
| GAT | global top-N (first version) | 0.686 ± 0.008 | 0.058 ± 0.004 |
| GCN | per-node top 5, hard negatives (final) | 0.697 ± 0.009 | **0.133 ± 0.005** |
| GAT | per-node top 5, hard negatives (final) | 0.705 ± 0.014 | **0.141 ± 0.005** |

(± = std over 3 seeds; AUC with random negatives; "linked" = share of co-evidence pairs that are direct SEMANTIC edges.)

Reading:
- **Under the same selection rule, GAT links 0.141 of co-evidence pairs vs cosine 0.128 (+10 % relative), GCN 0.133.**
  A real but small gain; GAT > GCN, as expected for noisy edges.
- **Global top-N selection was the problem of the first version**, not the model: it piles edges on hub nodes
  (cosine scores with global top-N also drop to 0.044).
- **Ceiling:** co-evidence turns are far apart (median 82-104 turns) and only 29-41 % of co-evidence pairs are inside
  each turn's cosine top-20; within that pool cosine ranks them *below* the other candidates (AUC 0.36-0.49; GNN
  0.41-0.57). Most evidence pairs are not "similar" in MiniLM terms, so any similarity-based semantic view links few
  of them. [I] The LLM-extracted paper-mode content and its entity edges may change this; the cache test will show.
- Validation AUC (conv 6, 0.80-0.83) is much higher than test (0.69-0.71): conversations differ a lot; 3 test
  conversations is a small sample.

## Results

### Pre-set test, 2026-12-16 [V]: **neither GCN nor GAT passes** (difference is exactly 0)

Paper-mode caches for all 10 conversations rebuilt (Qwen2.5-7B, `cache/locomo_Qwen_Qwen2_5_7B_Instruct_paper/`).
Run: `scripts/gnn_semantic_edges.py cache --no-qa` (log `logs/gnn_cache_noqa.log`, output
`results/gnn_semantic_edges/cache_test_noqa/`). Training: GCN best val AUC 0.856, GAT 0.850 (both stopped at epoch 22).

**Zero-change check: passes** (191/191, 156/156, 158/158 contexts identical to the untouched `PaperQueryEngine`).

**Stage 1, edge quality (test conv 7 / 8 / 9):** the GNN edges are better as edges, as in the proxy.

| Arm | AUC | Co-evidence pairs linked | Precision |
|---|---|---|---|
| cosine | 0.718 / 0.691 / 0.741 | 0.128 / 0.146 / 0.224 | 0.010 / 0.056 / 0.009 |
| GCN | 0.748 / 0.718 / 0.782 | 0.139 / 0.143 / 0.235 | 0.011 / 0.055 / 0.010 |
| GAT | 0.761 / 0.712 / 0.814 | 0.139 / 0.138 / 0.224 | 0.011 / 0.053 / 0.009 |

About 15 % of the edges change (conv 7: 352 of 2,362 replaced).

**Stage 2, contexts: identical for every arm.** GCN and GAT edges give the same context string as cosine for 505/505
questions; evidence recall 0.670 in all three arms (over the 503 questions that have evidence labels). **QA stage not run:** with identical contexts and temperature 0
the judge difference is 0 by construction, below the +0.02 threshold, so both arms fail the rule.

**Why: the semantic view is almost dead in paper mode.** Deleting *every* SEMANTIC edge leaves 504/505 test contexts
unchanged, and evidence recall is the same with and without (rechecked 2026-12-30 in 3 processes: 504, 505, 504
unchanged). Recall itself moves between processes, 0.670-0.678, because keyword search is not deterministic
([plan.md](plan.md), open questions); arms compared inside one process are not affected. Only the 15 highest-salience nodes are written in full, and a
node's salience is the Eq. 5 score of the edge that admitted it, `exp(λ1·w_Tq(type) + λ2·sim)`. The RRF anchors get
the intent's top weight, and so do nodes reached through the intent's preferred type (WHEN → TEMPORAL 0.7, ENTITY →
ENTITY 0.6, WHY → CAUSAL 0.7). Counted on all 505 questions (2026-12-30): every one of the 15 slots is an anchor or a
preferred-type node, none came through SEMANTIC (0.05–0.3). (Script:
ad-hoc check, logic: load conv 7–9, `replace_semantic(builder, g, [], [])`, compare contexts.)

**Not covered:** the semantic view also picks the causal candidates at build time (`_causal_candidates`, 2-hop
TEMPORAL/SEMANTIC). All arms reused causal edges built from the cosine view, so an effect through a rebuild is untested.

**Decision per the rule:** drop GNN semantic edges for paper mode; the semantic view is not the bottleneck. Open:
whether a GNN helps where similarity *does* drive the context (the RRF vector anchors, or the shipped query engine).
