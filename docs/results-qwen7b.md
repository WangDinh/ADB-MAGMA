# Results: shipped code vs paper version (Qwen2.5-7B, full LoCoMo)

Runs finished 2026-11-26. Setup and design choices: [paper-mode.md](paper-mode.md). Leakage details:
[eval-leakage.md](eval-leakage.md). Interactive version: `notebooks/02_compare_results.ipynb`.

All runs: Qwen2.5-7B-Instruct (vLLM, local) for building, answering **and** judging; MiniLM embeddings;
all 10 conversations, all 5 categories, 1,986 questions; one run each, temperature 0.

| Run | Flags |
|---|---|
| A — shipped, as released | defaults (best-of-3 picked by judge vs gold answer, gold category steers prompt/top-k/adversarial check) |
| B — shipped, no leakage | `--no-gold-category --best-of-n 1` (same graphs as A) |
| C — paper version | `--paper-mode` |

## LLM-judge score (2026-11-26) [V]

| | Multi-hop | Temporal | Open-dom. | Single-hop | Adversarial | **Overall** | "Not found" rate |
|---|---|---|---|---|---|---|---|
| n | 282 | 321 | 96 | 841 | 446 | 1,986 | |
| A — shipped, as released | 0.471 | 0.437 | 0.475 | **0.713** | **0.969** | **0.680** | 26.7 % |
| B — shipped, no leakage | 0.480 | **0.496** | 0.390 | 0.667 | 0.047 | 0.460 | 4.9 % |
| C — paper version | **0.482** | 0.312 | 0.192 | 0.639 | 0.845 | **0.589** | 41.8 % |
| Paper Table 1 (gpt-4o-mini, reference) | 0.528 | 0.650 | 0.517 | 0.776 | 0.742 | 0.700 | |

Other metrics (overall): F1 A 0.442 / B 0.227 / C 0.438; BLEU-1 A 0.218 / B 0.011 / C 0.190
(B's BLEU-1 near zero is unexplained — not investigated yet).

## Findings (2026-11-26)

1. **The shipped code's headline number depends on gold labels (A → B: 0.680 → 0.460).**
   Almost all of the drop is adversarial (0.969 → 0.047, 411 of 446 questions lost): the shipped pipeline only
   abstains when told the question is category 5, and its router can't predict 5. Without the adversarial
   category, A and B are close (B is better on temporal +0.06, worse on single-hop −0.05 and open-domain −0.09).
   Best-of-3-vs-gold itself adds little: answers are generated at temperature 0, so the 3 tries are usually identical.

2. **Under the same no-leak protocol, the paper version beats the shipped code overall (B → C: 0.460 → 0.589,
   716 wins / 753 ties / 517 losses)** — but only because it abstains on adversarial questions (+0.80).
   Excluding adversarial it is **worse**: multi-hop equal (0.480 vs 0.482), single-hop −0.03,
   temporal −0.18, open-domain −0.20.

3. **Neither no-leak version reaches the leaky shipped score (0.680) or the paper's 0.700** with this model.
   With an honest pipeline, Qwen-7B lands at 0.46–0.59 depending on how it handles abstention.

4. **The router is weak.** `detect_query_type` agrees with the gold category on 45 % of questions (58.5 %
   excluding adversarial). It sends 270 single-hop questions to the multi-hop prompt and 170 multi-hop
   questions to the single-hop prompt. Both B and C depend on it.

5. **Graphs differ a lot** (conversation 0): shipped = 419 events + 19 sessions, 10,897 links, all
   heuristic; paper = 419 events + 494 entity nodes, 4,388 links incl. 834 LLM-inferred causal edges.
   Paper build is ~10× faster here only because it parallelizes LLM calls (51 min vs ~6.5 h for the whole run).

## Why the paper version loses on temporal / open-domain (hypotheses, partly tested)

**Retrieval is not the cause** (checked 2026-12-01, `notebooks/01_explore_repo.ipynb` §5, LLM-free): on
conversation 0's 150 non-adversarial questions, the share of gold evidence turns in the context handed to the LLM
is **0.737 for paper mode vs 0.653 for shipped** (temporal 0.89 vs 0.87, open-domain 0.58 vs 0.27, multi-hop
0.47 vs 0.41, single-hop 0.80 vs 0.71), with fewer events (15 vs 19). So the losses below are in answering.

- **Temporal:** context lines carry the session date only (`<t:8 May 2023>`). The shipped context also includes
  the extracted *resolved* dates ("yesterday" → 7 May), which the paper's Eq. 7 doesn't mention, so paper mode
  leaves them out. Many misses are off-by-relative-date (e.g. "last year" not turned into 2022).
- **Open-domain:** the paper's QA prompt says "Use ONLY information explicitly stated in the context" and
  "If not present, respond Information not found", which conflicts with its own open-domain instruction to
  "make reasonable inferences". The 7B model resolves the conflict by abstaining (42 % abstention overall,
  vs 22 % of questions actually being adversarial).
- **Router mistakes** give the wrong per-category instruction in both B and C.

Note (2026-12-02): on MedMemoryBench a shared free-form prompt removed paper mode's abstention (45 % → 0.1 % "not
found") and turned a tie into a clear paper-mode win (0.366 vs 0.308; [results-medmemorybench.md](results-medmemorybench.md)).
This supports the answer-prompt hypothesis [I for LoCoMo: not yet rerun there].

## Caveats

- Qwen-7B is also the judge; absolute numbers aren't comparable to the paper's gpt-4o-mini judge.
- One run per configuration; open-domain has only 96 questions, so ±0.05 there is noise-level.
- Paper mode fills unspecified parameters (γ, beam width, thresholds) — see [paper-mode.md](paper-mode.md).
- Any fix chosen *after* seeing these results (e.g. adding resolved dates) must be reported as a separate variant.

## Possible next steps (moved to [plan.md](plan.md), 2026-12-15)

- Paper-mode variant with resolved dates in `<t:>` lines; variant with a softer prompt for open-domain.
- Give the shipped code a label-free adversarial check (run `validate_adversarial_answer` on every question)
  to see how much of A's adversarial score is recoverable without gold labels.
- Better router (e.g. LLM classifier) for both B and C.
- Investigate B's BLEU-1 ≈ 0.
