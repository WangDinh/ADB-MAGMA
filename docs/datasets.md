# Datasets

## LoCoMo — `data/locomo10.json` (committed)

10 conversations (two speakers each), 5,882 turns, 1,986 QA pairs.

| Category | Id | Count |
|---|---|---|
| Multi-hop | 1 | 282 |
| Temporal | 2 | 321 |
| Open-domain | 3 | 96 |
| Single-hop | 4 | 841 |
| Adversarial | 5 | 446 |

Structure per sample: `qa` (question, answer, evidence dia_ids like `D1:3`, category), `conversation`
(`speaker_a/b`, `session_N`, `session_N_date_time`), `event_summary`, `observation`, `session_summary`, `sample_id`.
Example: `conv-26` (Caroline/Melanie) — 19 sessions, 419 turns, 199 QA.

## LongMemEval — `data/longmemeval_s_cleaned.json` (not downloaded)

```bash
wget -P data/ https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
```

Small sample in `examples/longmemeval_sample.json`. Loader: `utils/load_longmemeval.py`.

## MedMemoryBench — `../MedMemoryBench` (separate clone)

Cloned 2026-11-25 from `github.com/AQ-MedAI/MedMemoryBench` into `/home/quang/Code/Ontology/MedMemoryBench`.

- Data is in Git LFS and fully pulled (`git lfs install --local && git lfs pull`) — no HuggingFace download needed.
  - `data/MedMemoryBench/` (zh, 589 MB, 20 personas) — default in `configs/dataset_config/medmemorybench.yaml`
  - `data/MedMemoryBench_EN/` (en, 444 MB, 20 personas) — set `root_dir` to use it
  - `data/locomo/` (18 MB)
  - missing: `data/AMA-Hub/` (AMA-Bench), `data/longmemeval-v2/` (optional)
- Evaluator only needs `persona_N/eval/{generated_dialogues, generated_dialogues_with_noise, generated_queries}.json`;
  the zh-only `background/` extras (`med_eve.db`, noise sessions) are generation-pipeline artifacts.
- Submodules not initialized: `methods/{HippoRAG, LightMem, MEM1, REMem}` → `git submodule update --init` if needed.
- github.com:443 from this machine sometimes times out; retrying works.
