# Running evaluations

Run everything from the repo root (scripts add the root to `sys.path`; default paths are cwd-relative).

## LoCoMo — `scripts/test_fixed_memory.py`

```bash
python scripts/test_fixed_memory.py --sample 0 --max-questions 10 --model Qwen/Qwen2.5-7B-Instruct
```

Flags that matter:

| Flag | Default | Note |
|---|---|---|
| `--sample N [N ...]` | `0` | conversation index 0–9 |
| `--max-questions` | **50 per sample** | set ≥ 260 for a full run |
| `--category-to-test` | `1,2,3,4` | add `5` for adversarial |
| `--best-of-n` | **3** | uses gold answers to pick — use `1` for fair runs ([eval-leakage.md](eval-leakage.md)) |
| `--n-workers` | 3 | parallel questions; vLLM handles more (try 8) |
| `--rebuild` | off | ignore cached graph |
| `--cache-dir` | `./locomo_trg_fixed` | actual dir becomes `./cache/locomo_<model>[_paper]/sample<N>…` |
| `--no-gold-category` | off | steer retrieval/answering with the engine's router, not `qa.category` |
| `--paper-mode` | off | paper-faithful pipeline, see [paper-mode.md](paper-mode.md); implies the two no-leak flags |
| `--ablation` | none | `basic_retrieval`, `no_causal`, `no_temporal`, `flat_graph` |
| `--score-only --input-results F` | | re-score a saved results file |

Output: `results/<model_normalized>[tags]/fixed_results_sample<N>.json` (`/`, `.`, `-` → `_`; tags `_paper`, `_nogold`, `_bo<N>`, `_abl-<name>`).

Full run:

```bash
python scripts/test_fixed_memory.py --sample 0 1 2 3 4 5 6 7 8 9 --max-questions 1000 \
  --best-of-n 1 --n-workers 8 --model Qwen/Qwen2.5-7B-Instruct
```

## Runtime (local Qwen2.5-7B, RTX 5090)

Measured end to end (2026-11-26): whole shipped run A ≈ 6.5 h (build + QA, all 10 conversations); paper-mode
build 51 min (parallel LLM calls). Estimates below are from 2026-11-25 (superseded by these numbers where they differ).

- **QA phase** (measured): ~3 s/question at 3 workers, best-of-3 → 1,540 questions (cat 1–4) ≈ 1.3 h;
  with cat 5 (1,986) ≈ 1.7 h. Best-of-1 and more workers should cut this a lot.
- **Memory build** (measured on sample 0): 17 min for 419 turns (2.1 s/turn, sequential) → ~4 h for all 5,882 turns. One-off, cached.
- **QA** (measured on sample 0, best-of-3, 8 workers): ~7 min for 199 questions.
- Full shipped run ≈ 4.2 h. Paper mode parallelizes the build (8 workers), so it should be much faster.

## MedMemoryBench — `scripts/test_medmemorybench.py` (added 2026-12-01)

```bash
python scripts/test_medmemorybench.py [--paper-mode] --magma-judge          # all 20 EN personas, label-free
python scripts/score_medmemorybench.py --summary results/medmem_<model>[tags]  # per-type table
```

Flags: `--answer-only` (reuse cached graphs), `--free-form` (shared free-form prompt), `--fit-context` (trim context
on overflow), `--redo-errors-from DIR` (re-answer only `ERROR:` answers). Tags `_paper`, `_freeform`, `_fit`.
Caches `./cache/medmem_<model>[_paper]/` (~2 GB each). Runtime and results:
[results-medmemorybench.md](results-medmemorybench.md). Needs vLLM with `--max-model-len 32768`.

## Caches

All built graphs go in one git-ignored folder, `cache/` (since 2026-12-16): `cache/locomo_<model>[_paper]/`,
`cache/medmem_<model>[_paper]/`, `cache/main/` (`main.py`). The old root-level caches were deleted on 2026-12-15
(by mistake: the request was to organize them); the first run of anything rebuilds them (times above).

## LongMemEval — `scripts/test_longmemeval_chunked.py`

```bash
python scripts/test_longmemeval_chunked.py --dataset examples/longmemeval_sample.json --max-questions 5
```

Not yet tried on the local model. Full data must be downloaded to `data/longmemeval_s_cleaned.json`.
