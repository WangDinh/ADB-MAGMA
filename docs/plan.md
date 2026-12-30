# Plan: MAGMA paper vs released code

Current state of the project; results live in the results files, this file has one line and a pointer per result.

## Goal

Find out (1) whether the released MAGMA code implements what the ACL 2026 paper describes, (2) how it scores with an
honest (label-free) evaluation, and (3) whether a paper-faithful version (`--paper-mode`) does better, on LoCoMo and
on a second benchmark (MedMemoryBench). All runs on a local Qwen2.5-7B-Instruct (vLLM), which also judges.

## Where we stand (2026-12-30)

- **Paper vs code** [V by reading the code]: the router, beam search, LLM causal edges, entity nodes, slow-path
  consolidation and Eq. 7 linearization are dead code or absent in the released code.
  [paper-vs-code-retrieval.md](paper-vs-code-retrieval.md), [paper-vs-code-memory-construction.md](paper-vs-code-memory-construction.md).
- **Leakage** [V]: the default LoCoMo eval uses gold answers (best-of-3) and gold categories. LoCoMo overall
  0.680 → 0.460 without them, almost all from adversarial. [eval-leakage.md](eval-leakage.md).
- **LoCoMo, paper mode** [V] (2026-11-26): 0.589 vs shipped no-leak 0.460, but only via abstention on adversarial;
  worse on temporal and open-domain. Its retrieval holds more gold evidence (0.737 vs 0.653, conversation 0), so the
  losses are in answering. [results-qwen7b.md](results-qwen7b.md).
- **MedMemoryBench** [V] (2026-12-01/02): tie with each config's own prompt (0.223 vs 0.227); with one shared
  free-form prompt (variant, designed after the baseline) paper mode wins 0.366 vs 0.308 (259 / 140 / 1,587
  per question). [results-medmemorybench.md](results-medmemorybench.md).
- Everything up to here committed and pushed to `github.com/WangDinh/ADB-MAGMA` (commit `4d0095b`, 2026-12-02).
- Later work is on the branch `gnn-thorough-test`, pushed, not merged into `main` (2026-12-30).
- **Built-memory caches deleted** (2026-12-15, by mistake; the request was to organize them into a folder). Caches now
  go in `cache/` (2026-12-16). LoCoMo paper mode is rebuilt (all 10 conversations, 2026-12-16); the others are not.
  Rebuild times: LoCoMo shipped ~4 h / paper ~1 h; MedMemoryBench shipped ~5.7 h / paper ~6.6 h (both together 8.3 h wall clock).
  Results JSONs in `results/` are kept, so scoring and notebook 02 still work; notebook 01 needs the LoCoMo
  conversation-0 shipped cache to re-execute.

## Decisions

- Fair comparisons use `--no-gold-category --best-of-n 1` (paper mode implies both). (2026-11-25)
- Fixes chosen after seeing results are reported as separate, labelled variants, never replacing a baseline. (2026-11-26)
- MedMemoryBench judge at temperature 0 (benchmark default 1.0 rejects format-only differences with Qwen-7B). (2026-12-01)
- **GCN/GAT semantic edges dropped** (2026-12-16): better edges (AUC +0.03–0.07) but identical contexts; paper mode
  ignores the semantic view (504/505 contexts unchanged with no SEMANTIC edges). [gnn-semantic-edges.md](gnn-semantic-edges.md)

- **Thorough GNN test** (2026-12-30): 10-fold, 3 seeds, MLP control. Trained embeddings in anchors + beam raise evidence
  recall 0.698 → 0.73-0.74, but the MLP gains as much as GCN/GAT, so the graph is not shown to help.
  QA stage: judge score 0.654 → GCN 0.676, GAT 0.675 (both pass the +0.02 rule), MLP 0.667 (fails); GCN/GAT vs MLP
  is within noise. One seed.
  [gnn-semantic-edges.md](gnn-semantic-edges.md), "Thorough GNN test" and "QA stage results".

## In progress

Nothing. To rerun a QA stage on a rented 24 GB GPU (Max CUDA >= 13.0, Python 3.11-3.14, 50 GB disk): clone the branch
there, copy `scripts/gnn_qa_run.py` into `results/gnn_semantic_edges/qa/`, move the old `answers.jsonl` away (finished
prompts are skipped), run `bash remote.sh 20`, then `bash remote.sh`.

## Next steps (none started)

1. LoCoMo with the shared free-form prompt for both configs (does the MedMemoryBench reversal hold on LoCoMo?).
2. Paper mode with resolved dates in the `<t:>` lines (LoCoMo temporal loss hypothesis).
3. Label-free adversarial check for the shipped code (`validate_adversarial_answer` on every question).
4. Better router (LLM classifier); the regex router matches the gold category on 45 % of LoCoMo questions.
5. Trained embeddings as a paper-mode option: QA on seeds 1 and 2 first (GCN/GAT pass by a thin margin on seed 0, and
   are not separable from the MLP), then MedMemoryBench.
6. MCD (multi-step clinical deduction) stays ~0.02 in every variant: open.

Before running any of these that decides something, fix the pass/fail rule here or in the results file first
(`experiment-rule` skill).

## Open questions

- **Keyword search was not repeatable; fixed 2026-12-30** [V] (`QueryEngine._indexed_nodes`). It kept an arbitrary subset
  of matches that changed with Python's hash seed, in the shipped code and paper mode: on conversations 7-9 the final
  15 nodes differed on 133/505 questions between two runs. All results before this date carry that noise; its size in
  judge score is unmeasured.
- Does the graph add anything over the MLP in QA? +0.008 to +0.009 on seed 0, intervals include 0.
- B's BLEU-1 ≈ 0 on LoCoMo (results-qwen7b.md), not investigated.
- Whether the free-form gains partly come from longer answers suiting the judges (avg 63 vs ≤ 10 words).
