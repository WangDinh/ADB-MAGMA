#!/usr/bin/env python3
"""
Score MAGMA answers on MedMemoryBench with the benchmark's OWN metric code
(../MedMemoryBench/metrics: string_contain / option_match / llm_judge / llm_judge_mcd).

Runs in its own process because MedMemoryBench and MAGMA both have a top-level `utils` package.
The judge is MedMemoryBench's LLMJudge pointed at JUDGE_MODEL / JUDGE_BASE_URL (default: the
local vLLM server from MAGMA's .env).

Usage (from the MAGMA repo root):
  python scripts/score_medmemorybench.py results/medmem_<model>/persona_1.json [more files...]
  python scripts/score_medmemorybench.py --summary results/medmem_<model>   # aggregate scored files

Each input `persona_N.json` (written by scripts/test_medmemorybench.py) is scored into
`persona_N_scored.json`; files already scored are skipped unless --force.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MAGMA_ROOT = Path(__file__).resolve().parents[1]
MMB_ROOT = Path(os.getenv("MEDMEMORYBENCH_ROOT", MAGMA_ROOT.parent / "MedMemoryBench"))
DATA_ROOT = MMB_ROOT / "data" / "MedMemoryBench_EN"

# Judge config: MAGMA's .env (OPENAI_BASE_URL / JUDGE_MODEL) unless JUDGE_* are set explicitly
try:
    from dotenv import dotenv_values
    _env = dotenv_values(MAGMA_ROOT / ".env")
except Exception:
    _env = {}
os.environ.setdefault("JUDGE_MODEL", _env.get("JUDGE_MODEL") or "Qwen/Qwen2.5-7B-Instruct")
os.environ.setdefault("JUDGE_BASE_URL", _env.get("OPENAI_BASE_URL") or os.getenv("OPENAI_BASE_URL", ""))
os.environ.setdefault("JUDGE_API_KEY", _env.get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY", "EMPTY"))

# Import MedMemoryBench's packages, not MAGMA's
sys.path = [p for p in sys.path if Path(p or ".").resolve() not in (MAGMA_ROOT, MAGMA_ROOT / "scripts")]
sys.path.insert(0, str(MMB_ROOT))
for mod in [m for m in sys.modules if m == "utils" or m.startswith("utils.")]:
    del sys.modules[mod]

from metrics import MetricsCalculator, MetricsAggregator  # noqa: E402
from metrics.base import MetricResult  # noqa: E402
import utils.llm_client as _mmb_llm_client  # noqa: E402

_JUDGE_T = [1.0]  # recorded in each scored record


def _patch_judge_temperature(temperature):
    """LLMJudge._ensure_client hard-codes temperature=1.0 (meant for gpt-5.1). A 7B local judge is
    much noisier at 1.0, so we allow overriding it; prompts and parsing stay the benchmark's."""
    orig = _mmb_llm_client.create_llm_client
    _JUDGE_T[0] = temperature

    def create(*a, **kw):
        kw["temperature"] = temperature
        return orig(*a, **kw)
    _mmb_llm_client.create_llm_client = create

TYPE_ORDER = ["entity_exact_match", "temporal_localization", "state_update", "multiple_choice",
              "inference_generation", "multi_hop_clinical_deduction"]
ABBR = {"entity_exact_match": "EEM", "temporal_localization": "TLA", "state_update": "SUA",
        "multiple_choice": "MQ", "inference_generation": "IG", "multi_hop_clinical_deduction": "MCD"}


def load_gold(persona_id: int) -> dict:
    with open(DATA_ROOT / f"persona_{persona_id}" / "eval" / "generated_queries.json", encoding="utf-8") as f:
        return {q["query_id"]: q for q in json.load(f)["queries"]}


def score_file(path: Path, calc: MetricsCalculator, workers: int, force: bool) -> Path:
    out = path.with_name(path.stem + "_scored.json")
    if out.exists() and not force:
        print(f"skip (already scored): {out}")
        return out
    data = json.load(open(path))
    gold = load_gold(data["persona_id"])

    def score(rec):
        q = gold[rec["query_id"]]
        answers = q.get("answers", [])
        r = calc.compute(
            query_id=q["query_id"], query_type=q["query_type"], model_output=rec["model_output"],
            expected_answers=[a.get("content", "") for a in answers if a.get("is_correct")],
            question=q["question"], answers_data=answers, metadata=q.get("metadata", {}))
        d = r.to_dict()
        d.update({"persona_id": data["persona_id"], "checkpoint_session": rec["session_id"],
                  "judge_model": os.environ["JUDGE_MODEL"], "judge_temperature": _JUDGE_T[0],
                  "predicted_category": rec.get("predicted_category")})
        return d

    with ThreadPoolExecutor(max_workers=workers) as pool:
        scored = list(pool.map(score, data["results"]))
    json.dump({**{k: v for k, v in data.items() if k != "results"}, "scored": scored},
              open(out, "w"), indent=1, ensure_ascii=False)
    s = summarize(scored)
    print(f"{out}: n={s['total']} acc={s['overall_accuracy']:.3f} avg={s['overall_avg_score']:.3f}")
    return out


def summarize(scored: list) -> dict:
    agg = MetricsAggregator()
    for d in scored:
        agg.add_result(MetricResult(**{k: d[k] for k in ("query_id", "query_type", "score", "is_correct",
                                                         "model_output", "expected_answer", "question", "details")}))
    return agg.get_summary()


def print_summary(result_dir: Path):
    files = sorted(result_dir.glob("persona_*_scored.json"), key=lambda p: int(p.stem.split("_")[1]))
    scored = [d for f in files for d in json.load(open(f))["scored"]]
    if not scored:
        print("no scored files")
        return
    s = summarize(scored)
    personas = [int(f.stem.split("_")[1]) for f in files]
    print(f"{result_dir}: personas {personas} ({len(personas)}), questions {s['total']}")
    print(f"{'type':<32}{'n':>5}{'acc':>8}{'avg_score':>11}")
    for t in TYPE_ORDER:
        if t in s["by_type"]:
            st = s["by_type"][t]
            print(f"{t + ' (' + ABBR[t] + ')':<32}{st['total']:>5}{st['accuracy']:>8.3f}{st['avg_score']:>11.3f}")
    macro_acc = sum(s["by_type"][t]["accuracy"] for t in s["by_type"]) / len(s["by_type"])
    macro_avg = sum(s["by_type"][t]["avg_score"] for t in s["by_type"]) / len(s["by_type"])
    print(f"{'overall (micro)':<32}{s['total']:>5}{s['overall_accuracy']:>8.3f}{s['overall_avg_score']:>11.3f}")
    print(f"{'overall (macro over types)':<32}{'':>5}{macro_acc:>8.3f}{macro_avg:>11.3f}")
    json.dump({"personas": personas, **s, "macro_accuracy": macro_acc, "macro_avg_score": macro_avg},
              open(result_dir / "summary_medmemorybench.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--summary", help="result dir to aggregate *_scored.json files")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--judge-temperature", type=float, default=0.0,
                    help="judge sampling temperature (benchmark default 1.0; we use 0.0 for a local 7B judge)")
    args = ap.parse_args()
    _patch_judge_temperature(args.judge_temperature)

    if args.files:
        calc = MetricsCalculator(judge_model=os.environ["JUDGE_MODEL"], judge_api_key=os.environ["JUDGE_API_KEY"],
                                 judge_base_url=os.environ["JUDGE_BASE_URL"], language="en")
        for f in args.files:
            score_file(Path(f), calc, args.workers, args.force)
    if args.summary:
        print_summary(Path(args.summary))


if __name__ == "__main__":
    main()
