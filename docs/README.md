# Notes

Detailed working notes, one topic per file. `CLAUDE.md` keeps only the short version and points here.

| Note | Topic |
|---|---|
| [eval-leakage.md](eval-leakage.md) | Gold answers / gold category labels leaking into the default LoCoMo eval |
| [paper-vs-code-retrieval.md](paper-vs-code-retrieval.md) | Query side: router, RRF anchors, beam search, hyperparameters, context linearization |
| [paper-vs-code-memory-construction.md](paper-vs-code-memory-construction.md) | Write side: causal/entity edges, fast/slow path, extraction prompt |
| [paper-vs-code-evaluation.md](paper-vs-code-evaluation.md) | Judge prompt, ablations, settings that do match the paper |
| [paper-mode.md](paper-mode.md) | Paper-faithful re-implementation (`--paper-mode`), design choices, comparison runs |
| [results-qwen7b.md](results-qwen7b.md) | Full LoCoMo results: shipped (with/without leakage) vs paper version, Qwen-7B |
| [results-medmemorybench.md](results-medmemorybench.md) | MedMemoryBench (EN, 20 personas): shipped vs paper version, label-free, Qwen-7B; free-form answer variant |
| [local-llm-setup.md](local-llm-setup.md) | Running everything on a local vLLM model instead of OpenAI |
| [running-evals.md](running-evals.md) | How to run evals, flags that matter, runtime estimates |
| [datasets.md](datasets.md) | LoCoMo, LongMemEval, and the MedMemoryBench clone |

Paper: `paper/MAGMA_ACL2026.pdf` (ACL 2026, arXiv 2601.03236). Section/equation numbers in these notes refer to it.
