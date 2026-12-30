#!/usr/bin/env python3
"""Build (only) the LoCoMo memory caches, no QA. Skips samples whose graph.json exists (resumable).

    python scripts/build_locomo_cache.py --paper-mode --sample 0 1 2 ... --model Qwen/Qwen2.5-7B-Instruct
Cache: ./cache/locomo_<model>[_paper]/sample<N>/ (same path as scripts/test_fixed_memory.py).
"""
import argparse, os, sys, time, warnings, logging
from pathlib import Path
from dotenv import load_dotenv
warnings.filterwarnings("ignore")
load_dotenv()
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.load_dataset import load_locomo_dataset
from memory.memory_builder import MemoryBuilder
from memory.paper_mode import PaperMemoryBuilder
logging.basicConfig(level=logging.WARNING)


def cache_dir_for(model: str, paper_mode: bool, sample_id: int) -> str:
    name = model.replace(".", "_").replace("-", "_").replace("/", "_") + ("_paper" if paper_mode else "")
    return f"./cache/locomo_{name}/sample{sample_id}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/locomo10.json")
    ap.add_argument("--sample", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--paper-mode", action="store_true")
    ap.add_argument("--workers", type=int, default=None, help="parallel LLM calls (paper mode; default PAPER_PARAMS)")
    args = ap.parse_args()
    samples = load_locomo_dataset(args.dataset)
    for sid in args.sample:
        cdir = cache_dir_for(args.model, args.paper_mode, sid)
        if (Path(cdir) / "graph.json").exists():
            print(f"sample {sid}: cached, skip", flush=True)
            continue
        t0 = time.time()
        cls = PaperMemoryBuilder if args.paper_mode else MemoryBuilder
        kw = {"params": {"build_workers": args.workers}} if (args.paper_mode and args.workers) else {}
        builder = cls(cache_dir=cdir, llm_model=args.model, embedding_model="minilm", **kw)
        if not builder.llm_controller:
            raise RuntimeError("no LLM controller - refusing to build a fallback-mode memory")
        stats = builder.build_memory(samples[sid])
        builder.save()
        print(f"sample {sid}: built in {time.time() - t0:.0f} s, {stats}", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
