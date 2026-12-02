#!/usr/bin/env python3
"""
MAGMA on MedMemoryBench (English split), without evaluation leakage.

Two configurations:
  default        "shipped": MemoryBuilder + QueryEngine + AnswerFormatter.build_qa_prompt, i.e. the LoCoMo
                 pipeline with --no-gold-category --best-of-n 1 (category from the engine's own router,
                 memory/paper_mode.py:predict_category; one answer; no gold answer anywhere).
  --paper-mode   paper-faithful PaperMemoryBuilder + PaperQueryEngine + build_paper_qa_prompt.

Protocol (MedMemoryBench's benchmarks/medmemorybench/dataset.py, "independent" mode, clean dialogues):
sessions are injected in order and the queries attached to session 10, 20, ..., 100 are asked with
memory holding sessions <= that session. Here memory is built once per persona (cached) and, for each
checkpoint (largest first), nodes of later sessions are deleted from the graph, vector index and keyword
index before the questions of that checkpoint are answered. Node contents never see later sessions
(extraction only uses the neighbouring turns of the same session); see docs/results-medmemorybench.md.

The answering side reads only the question text and its checkpoint session. The question type is NOT
used: the one format hint we add is the benchmark's multiple-choice answer requirement when the
question text itself lists options ("A. ...", "B. ..."). Scoring (gold answers, types) happens afterwards
in scripts/score_medmemorybench.py with MedMemoryBench's own metrics.

Usage (from the repo root):
  python scripts/test_medmemorybench.py --personas 1 --max-questions 10 --model Qwen/Qwen2.5-7B-Instruct
  python scripts/test_medmemorybench.py --personas 1 2 3 --paper-mode --model Qwen/Qwen2.5-7B-Instruct
Results: results/medmem_<model>[_paper]/persona_<N>.json (+ _scored.json); personas whose result
file exists are skipped (resumable). Cache: ./medmem_cache_<model>[_paper]/persona<N>/.
"""

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

from dotenv import load_dotenv  # noqa: E402

load_dotenv()
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO_ROOT))

from tqdm import tqdm  # noqa: E402

from memory.graph_db import NodeType  # noqa: E402
from memory.memory_builder import MemoryBuilder  # noqa: E402
from memory.paper_mode import (PaperMemoryBuilder, PaperQueryEngine, build_paper_qa_prompt,  # noqa: E402
                               predict_category)
from memory.query_engine import QueryEngine  # noqa: E402
from utils.load_medmemorybench import DEFAULT_ROOT, load_persona  # noqa: E402

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("medmem")
logger.setLevel(logging.INFO)

# Benchmark's own multiple-choice answer requirement (utils/prompts_qa.py, medmemorybench_en_multiple_choice_qa).
# Added only when the question text itself contains lettered options.
MC_REQUIREMENT = ("[ANSWER REQUIREMENTS] Select all correct options and provide only the option letter(s) "
                  "(e.g., B or B,D). No explanation needed.")
MC_OPTION_RE = re.compile(r"(?m)^\s*[A-F][\.\)]\s+\S")


def has_options(question: str) -> bool:
    return len(MC_OPTION_RE.findall(question)) >= 2


# --free-form variant (added after the baseline run; report separately). MAGMA's QA prompts ask for 2-15
# word answers and the shipped extract_answer keeps only the first sentence, so questions where the patient
# asks for advice ("inference_generation") can never be answered. This prompt is the SAME for every question
# and both configs (only retrieval/context differ); the model decides from the question text alone whether a
# short fact or a doctor-style reply is needed. No question type or gold field is used.
FREEFORM_PROMPT = """You are helping a doctor answer a patient, using memory of the past conversations between this patient and their doctor.

Memory (retrieved from past sessions):
{context}

Question: {question}

How to answer:
- If the question asks for a specific fact (a name, date, value, medication, diagnosis, event), answer it directly and briefly using the memory.
- If the patient is asking for advice, reassurance or what to do, reply as their doctor would, in 2-5 sentences, using this patient's own history from the memory (conditions, medications, recent changes, concerns, preferences).
- If the question lists lettered options, follow the answer requirements given in the question.
- If the memory does not contain a needed fact, say so briefly; for advice questions still give the best guidance the memory supports.

Answer:"""

# --fit-context: prompts over the server limit (max-model-len 32768 minus 1000 output tokens) fail with a
# 400 error in the baseline. On that error, retry with the context cut to its first FIT_KEEP fraction of
# lines, repeatedly (crude: drops the tail of the context, whatever it holds). Only affects questions that
# would otherwise fail, so all other answers are unchanged.
FIT_KEEP = 0.8
FIT_MAX_TRIES = 8


def _is_context_overflow(err: Exception) -> bool:
    s = str(err)
    return "maximum context length" in s or "reduce the length" in s


class ParallelMemoryBuilder(MemoryBuilder):
    """Shipped MemoryBuilder with its two per-turn LLM calls (extract_event and
    TemporalResonanceGraphMemory._extract_event) precomputed in a thread pool. Insertion, linking and
    every other step then run unchanged and in order through MemoryBuilder.build_memory, which
    receives the precomputed results. Only scheduling changes (the shipped builder is sequential)."""

    build_workers = 16

    def build_memory(self, sample):
        items = []
        for session_id in sorted(sample.conversation.sessions.keys()):
            session = sample.conversation.sessions[session_id]
            ts = self.temporal_parser.parse_session_timestamp(session.date_time)
            turns = list(session.turns)
            for i, turn in enumerate(turns):
                items.append((session_id, ts, turn, turns[i - 1] if i > 0 else None,
                              turns[i + 1] if i < len(turns) - 1 else None))

        orig_extract_event = self.extract_event
        orig_trg_extract = self.trg._extract_event

        def work(item):
            session_id, ts, turn, prev_turn, next_turn = item
            ev = orig_extract_event(turn, session_id, ts, prev_turn, next_turn)
            return (session_id, turn.dia_id), ev, orig_trg_extract(ev['content'], ev['metadata'])

        with ThreadPoolExecutor(max_workers=self.build_workers) as pool:
            done = list(tqdm(pool.map(work, items), total=len(items), desc="LLM extraction (parallel)"))
        events = {key: ev for key, ev, _ in done}
        narratives = {ev['content']: nar for _, ev, nar in done}

        self.extract_event = lambda turn, session_id, timestamp, prev_turn=None, next_turn=None: \
            events[(session_id, turn.dia_id)]
        self.trg._extract_event = lambda content, metadata=None: \
            narratives[content] if content in narratives else orig_trg_extract(content, metadata)
        try:
            return super().build_memory(sample)
        finally:
            del self.extract_event  # back to the class method
            self.trg._extract_event = orig_trg_extract


def model_dir_name(model: str) -> str:
    return model.replace(".", "_").replace("-", "_").replace("/", "_")


def variant_note(args) -> str:
    notes = []
    if args.free_form:
        notes.append("free-form prompt (FREEFORM_PROMPT), no answer truncation")
    if args.fit_context:
        notes.append("context trimmed and retried on context-length errors")
    if args.redo_errors_from:
        notes.append(f"failed answers re-done from {args.redo_errors_from}")
    return ("; VARIANT: " + "; ".join(notes)) if notes else ""


def prune_after(builder, max_session: int) -> int:
    """Delete event nodes of sessions > max_session from graph, vector index and keyword index."""
    graph = builder.trg.graph_db
    drop = [nid for nid, n in graph.nodes.items()
            if n.node_type == NodeType.EVENT and int(n.attributes.get('session_id', 0)) > max_session]
    for nid in drop:
        graph.delete_node(nid)
    vdb = builder.trg.vector_db
    if hasattr(vdb, 'entries') and hasattr(vdb, '_rebuild_index'):  # FAISS: rebuild once
        for nid in drop:
            vdb.entries.pop(nid, None)
        vdb._rebuild_index()
    else:
        for nid in drop:
            vdb.delete_vector(nid)
    drop_set = set(drop)
    for key in list(builder.node_index):
        builder.node_index[key] -= drop_set
        if not builder.node_index[key]:
            del builder.node_index[key]
    return len(drop)


def get_builder(args, persona_id: int, sample, n_sessions: int):
    tag = "_paper" if args.paper_mode else ""
    cache_dir = Path(args.cache_root or f"./medmem_cache_{model_dir_name(args.model)}{tag}") / f"persona{persona_id}"
    if args.paper_mode:
        builder = PaperMemoryBuilder(cache_dir=str(cache_dir), llm_model=args.model,
                                     params={'build_workers': args.build_workers})
    else:
        builder = ParallelMemoryBuilder(cache_dir=str(cache_dir), llm_model=args.model)
        builder.build_workers = args.build_workers
    meta_file = cache_dir / "medmem_meta.json"
    meta = json.load(open(meta_file)) if meta_file.exists() else {}
    if not args.rebuild and meta.get('n_sessions', 0) >= n_sessions and (cache_dir / "graph.json").exists():
        builder.load()
        logger.info(f"persona {persona_id}: loaded cache {cache_dir} ({meta})")
        return builder, meta
    if args.answer_only:
        raise RuntimeError(f"--answer-only but no usable cache at {cache_dir}")
    if not builder.llm_controller:
        raise RuntimeError("No LLM controller (OPENAI_API_KEY unset?) - refusing to build a fallback-mode memory")
    t0 = time.time()
    stats = builder.build_memory(sample)
    builder.save()
    meta = {'n_sessions': n_sessions,
            'n_turns': sum(len(s.turns) for s in sample.conversation.sessions.values()),
            'build_seconds': round(time.time() - t0, 1), 'build_workers': args.build_workers,
            'stats': {k: v for k, v in stats.items() if isinstance(v, (int, float, str))}}
    json.dump(meta, open(meta_file, "w"), indent=1)
    logger.info(f"persona {persona_id}: built memory in {meta['build_seconds']}s ({meta['n_turns']} turns)")
    return builder, meta


def answer(builder, query_engine, question: str, paper_mode: bool,
           free_form: bool = False, fit_context: bool = False) -> dict:
    """One label-free answer. Mirrors TestHarness._answer_question_single (best-of-1)."""
    t0 = time.time()
    category = predict_category(query_engine, question)
    top_k = 30 if category == 1 else 15
    _, context = query_engine.query(question, top_k=top_k)
    mc = has_options(question)
    prompt_question = f"{question}\n\n{MC_REQUIREMENT}" if mc else question

    def make_prompt(ctx):
        if free_form:
            return FREEFORM_PROMPT.format(context=ctx, question=prompt_question)
        if paper_mode:
            return build_paper_qa_prompt(ctx, prompt_question, category)
        return builder.answer_formatter.build_qa_prompt(ctx, prompt_question, category=category)

    ctx, trimmed = context, 0
    raw = out = None
    for _ in range(FIT_MAX_TRIES if fit_context else 1):
        try:
            raw = builder.llm_controller.llm.get_completion(make_prompt(ctx), response_format={"type": "text"},
                                                            temperature=0.0)
            if free_form:
                out = raw.strip()  # no first-sentence truncation, no adversarial rewrite
            else:
                out = builder.answer_formatter.extract_answer(raw.strip(), prompt_question)
                out = builder.answer_formatter.validate_adversarial_answer(prompt_question, out, category)
            break
        except Exception as e:
            if fit_context and _is_context_overflow(e):
                lines = ctx.splitlines()
                ctx = "\n".join(lines[:max(1, int(len(lines) * FIT_KEEP))])
                trimmed += 1
                continue
            logger.error(f"answer generation failed: {e}")
            raw, out = f"ERROR: {e}", "Error generating answer"
            break
    if out is None:
        raw, out = "ERROR: context still too long after trimming", "Error generating answer"
    rec = {'predicted_category': category, 'top_k': top_k, 'mc_format': mc, 'raw_output': raw,
           'model_output': out, 'context': ctx, 'query_time': round(time.time() - t0, 2)}
    if free_form:
        rec['free_form'] = True
    if trimmed:
        rec['context_trims'] = trimmed
    return rec


def run_persona(args, persona_id: int, out_file: Path):
    _, queries = load_persona(persona_id, root=args.data_root)
    order = {q.query_id: i for i, q in enumerate(queries)}
    queries.sort(key=lambda q: (q.session_id, order[q.query_id]))
    if args.max_questions:
        queries = queries[:args.max_questions]

    # --redo-errors-from DIR: keep DIR's answers, re-answer only the ones that failed ("ERROR: ...").
    base = None
    if args.redo_errors_from:
        base_file = Path(args.redo_errors_from) / out_file.name
        base = json.load(open(base_file))
        redo = {r['query_id'] for r in base['results'] if str(r.get('raw_output', '')).startswith('ERROR:')}
        logger.info(f"persona {persona_id}: {len(redo)} failed answers to redo from {base_file}")
        if not redo:
            out_file.parent.mkdir(parents=True, exist_ok=True)
            json.dump(base, open(out_file, "w"), indent=1, ensure_ascii=False)
            return
        all_queries, queries = queries, [q for q in queries if q.query_id in redo]
    n_sessions = max(q.session_id for q in (all_queries if base else queries))
    sample, _ = load_persona(persona_id, root=args.data_root, max_session=n_sessions)

    t_build = time.time()
    builder, meta = get_builder(args, persona_id, sample, n_sessions)
    build_wall = time.time() - t_build

    results = []
    t_qa = time.time()
    checkpoints = sorted({q.session_id for q in queries}, reverse=True)
    for cp in checkpoints:
        pruned = prune_after(builder, cp)
        engine = (PaperQueryEngine(builder.trg, builder.node_index) if args.paper_mode
                  else QueryEngine(builder.trg, builder.node_index))
        n_events = sum(1 for n in builder.trg.graph_db.nodes.values() if n.node_type == NodeType.EVENT)
        cp_queries = [q for q in queries if q.session_id == cp]
        logger.info(f"persona {persona_id} checkpoint {cp}: {n_events} events (pruned {pruned}), "
                    f"{len(cp_queries)} questions")

        def run(q):
            rec = {'query_id': q.query_id, 'session_id': q.session_id, 'question': q.question,
                   'events_in_memory': n_events}
            rec.update(answer(builder, engine, q.question, args.paper_mode,
                              free_form=args.free_form, fit_context=args.fit_context))
            return rec

        with ThreadPoolExecutor(max_workers=args.n_workers) as pool:
            results.extend(pool.map(run, cp_queries))

    # Optional: MAGMA's own (LoCoMo-style) Evaluator judge. Gold is read only here, after answering.
    if args.magma_judge:
        from memory.evaluator import Evaluator
        evaluator = Evaluator(llm_controller=builder.llm_controller, use_llm_judge=True)
        gold = {q.query_id: q.gold for q in queries}

        def judge(rec):
            g = gold[rec['query_id']]
            correct = [a.get('content', '') for a in g.get('answers', []) if a.get('is_correct')]
            if g.get('query_type') == 'multiple_choice':
                correct = [c.split('.')[0].strip() for c in correct]
            try:
                ev = evaluator.evaluate_answer(rec['question'], ", ".join(correct), rec['model_output'])
                rec['magma_judge'] = ev.get('llm_judge_score')
                rec['magma_f1'] = (ev.get('metrics') or {}).get('f1')
            except Exception as e:
                logger.warning(f"MAGMA judge failed for {rec['query_id']}: {e}")
            return rec

        with ThreadPoolExecutor(max_workers=args.n_workers) as pool:
            results = list(pool.map(judge, results))

    if base:  # merge the re-answered records into the base run's results
        new = {r['query_id']: r for r in results}
        for r in new.values():
            r['redone'] = True
        results = [new.get(r['query_id'], r) for r in base['results']]
        queries = all_queries

    out = {
        'persona_id': persona_id, 'config': 'paper' if args.paper_mode else 'shipped', 'model': args.model,
        'protocol': 'MedMemoryBench EN, clean dialogues, independent mode, checkpoint every 10 sessions; '
                    'no gold category/type, best-of-1' + variant_note(args),
        'n_questions': len(results), 'checkpoints': sorted(checkpoints),
        'memory': meta, 'build_wall_seconds': round(build_wall, 1), 'qa_seconds': round(time.time() - t_qa, 1),
        'results': sorted(results, key=lambda r: order[r['query_id']]),
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_suffix(".tmp")
    json.dump(out, open(tmp, "w"), indent=1, ensure_ascii=False)
    tmp.rename(out_file)
    logger.info(f"persona {persona_id}: wrote {out_file} ({len(results)} answers, qa {out['qa_seconds']}s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--personas", type=int, nargs="+", default=list(range(1, 21)))
    ap.add_argument("--paper-mode", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--max-questions", type=int, default=None, help="per persona, in checkpoint order")
    ap.add_argument("--n-workers", type=int, default=8, help="parallel questions")
    ap.add_argument("--build-workers", type=int, default=16, help="parallel LLM calls while building")
    ap.add_argument("--data-root", default=str(DEFAULT_ROOT))
    ap.add_argument("--cache-root", default=None, help="default ./medmem_cache_<model>[_paper]")
    ap.add_argument("--results-dir", default=None, help="default results/medmem_<model>[_paper]")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--no-score", action="store_true", help="skip MedMemoryBench scoring")
    ap.add_argument("--magma-judge", action="store_true", help="also run MAGMA's Evaluator LLM judge")
    ap.add_argument("--answer-only", action="store_true", help="never build memory; require the cache")
    ap.add_argument("--free-form", action="store_true",
                    help="variant: one shared free-form prompt for all questions, no answer truncation")
    ap.add_argument("--fit-context", action="store_true",
                    help="variant: on a context-length error, trim the context and retry")
    ap.add_argument("--redo-errors-from", default=None,
                    help="results dir of an earlier run: copy it, re-answer only failed answers (implies "
                         "--answer-only --fit-context)")
    args = ap.parse_args()
    if args.redo_errors_from:
        args.answer_only = args.fit_context = True

    tag = ("_paper" if args.paper_mode else "") + ("_freeform" if args.free_form else "") + \
          ("_fit" if args.fit_context else "")
    results_dir = Path(args.results_dir or f"results/medmem_{model_dir_name(args.model)}{tag}")
    print(f"config={'paper' if args.paper_mode else 'shipped'} model={args.model} personas={args.personas} "
          f"results={results_dir}", flush=True)
    for pid in args.personas:
        out_file = results_dir / f"persona_{pid}.json"
        if out_file.exists():
            print(f"persona {pid}: {out_file} exists, skipping", flush=True)
        else:
            t0 = time.time()
            run_persona(args, pid, out_file)
            print(f"persona {pid}: done in {time.time() - t0:.0f}s", flush=True)
        if not args.no_score:
            subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "score_medmemorybench.py"), str(out_file)],
                           check=False)
    if not args.no_score:
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "score_medmemorybench.py"),
                        "--summary", str(results_dir)], check=False)


if __name__ == "__main__":
    main()
