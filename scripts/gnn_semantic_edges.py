#!/usr/bin/env python3
"""GCN / GAT link prediction for the SEMANTIC view. Rule and results: docs/gnn-semantic-edges.md.

    # CPU-only proxy (raw turn text, no LLM, no cache): stage 1 edge quality only
    CUDA_VISIBLE_DEVICES= python scripts/gnn_semantic_edges.py proxy --seeds 0 1 2
    # the pre-set test on the paper-mode caches: stages 1-3 (needs the vLLM server for stage 3)
    python scripts/gnn_semantic_edges.py cache [--no-qa] [--workers 4]

Split by conversation: train 0-5, validation 6 (early stopping only), test 7-9.
"""
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from memory import gnn_edges as G

TRAIN, VAL, TEST = [0, 1, 2, 3, 4, 5], [6], [7, 8, 9]
ARMS = ['cosine', 'gcn', 'gat']

# Fixed before any result (docs/gnn-semantic-edges.md). Same prompt for every arm.
LOCOMO_FREEFORM_PROMPT = """Below is memory retrieved from past conversations between two people. Each line starts with the date of the session it comes from (<t:...>).

Memory:
{context}

Question: {question}

How to answer:
- Answer briefly and directly (a short phrase or one sentence), using the memory.
- For questions about when something happened, give an absolute date or period, working out relative expressions ("yesterday", "last week", "last year") from the session date of that line.
- You may make reasonable inferences from what the memory says.
- Answer "Information not found" only if the memory contains nothing relevant to the question.

Answer:"""


def proxy(args):
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    data = json.load(open(args.dataset))
    t0 = time.time()
    graphs = {i: G.graph_from_raw_turns(f"conv{i}", data[i]['conversation'], data[i]['qa'], enc) for i in range(10)}
    print(f"graphs built in {time.time() - t0:.0f} s: " + ", ".join(
        f"{i}: {g.n} nodes, {g.pos_pairs.shape[0]} pos, {g.cos_edges.shape[1]} cos edges" for i, g in graphs.items()), flush=True)
    rows = []
    def evaluate(label, model, seed):
        for i in TEST:
            g = graphs[i]
            z = G.embed(model, g)
            edges = g.cos_edges.T if model is None else G.new_semantic_pairs(z, g)
            q = G.edge_quality(z, g, edges)
            rows.append({'arm': label, 'seed': seed, 'conv': i, **q})
    evaluate('cosine', None, -1)
    for kind in args.kinds:
        for seed in args.seeds:
            t0 = time.time()
            model, info = G.train(kind, [graphs[i] for i in TRAIN], [graphs[i] for i in VAL], seed=seed)
            print(f"{kind} seed {seed}: best val AUC {info['best_val_auc']:.4f}, {info['epochs_run']} epochs, "
                  f"{time.time() - t0:.0f} s", flush=True)
            evaluate(kind, model, seed)
    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, f'proxy_stage1{args.tag}.json')
    json.dump(rows, open(out, 'w'), indent=1)
    # summary: pooled over test conversations (weighted by pairs), mean over seeds
    print("\nStage 1 on test conversations 7-9 (raw-turn proxy)")
    print(f"{'arm':8s} {'AUC':>7s} {'co-evid linked':>15s} {'precision':>10s} {'edges':>7s}")
    for arm in ['cosine'] + list(args.kinds):
        r = [x for x in rows if x['arm'] == arm]
        seeds = sorted({x['seed'] for x in r})
        aucs, links, precs, ne = [], [], [], []
        for s in seeds:
            rs = [x for x in r if x['seed'] == s]
            w = np.array([x['n_pos'] for x in rs], float)
            aucs.append(np.average([x['auc'] for x in rs], weights=w))
            links.append(sum(x['coevidence_linked'] * x['n_pos'] for x in rs) / w.sum())
            precs.append(sum(x['precision'] * x['n_edges'] for x in rs) / sum(x['n_edges'] for x in rs))
            ne.append(sum(x['n_edges'] for x in rs))
        sd = lambda v: f"±{np.std(v):.3f}" if len(v) > 1 else ""
        print(f"{arm:8s} {np.mean(aucs):7.3f}{sd(aucs)} {np.mean(links):10.3f}{sd(links)} {np.mean(precs):8.3f} {int(np.mean(ne)):7d}")
    print(f"saved {out}")


# ------------------------------------------------------------------------------------------------ pre-set test

def load_builder(cache_root, i, model):
    from memory.paper_mode import PaperMemoryBuilder
    b = PaperMemoryBuilder(cache_dir=f"{cache_root}/sample{i}", llm_model=model, embedding_model="minilm")
    if not os.path.exists(f"{cache_root}/sample{i}/graph.json"):
        raise FileNotFoundError(f"no cache for conversation {i}: build it with scripts/build_locomo_cache.py --paper-mode")
    b.load()
    return b


def replace_semantic(builder, cg, pairs, weights):
    """Delete every SEMANTIC link and add `pairs` (node indices of cg) instead."""
    from memory.graph_db import Link, LinkType
    g = builder.trg.graph_db
    for lid in [lid for lid, l in g.links.items() if l.link_type == LinkType.SEMANTIC]:
        g.delete_link(lid)
    ev = cg.extra['event_ids']
    for (a, b), w in zip(pairs, weights):
        g.add_link(Link(source_node_id=ev[a], target_node_id=ev[b], link_type=LinkType.SEMANTIC,
                        properties={'sub_type': 'SIMILAR_TO', 'weight': float(w)}))


def evidence_recall(context, evidence):
    import re
    refs = set(re.findall(r"<ref:([^>]+)>", context))
    gold = set(G.parse_evidence(evidence))
    return len(gold & refs) / len(gold) if gold else None


def paired_bootstrap(diff, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), (n, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def cache_test(args):
    from concurrent.futures import ThreadPoolExecutor
    from memory.paper_mode import PaperQueryEngine
    from memory.evaluator import Evaluator
    data = json.load(open(args.dataset))
    model_dir = args.model.replace(".", "_").replace("-", "_").replace("/", "_")
    cache_root = f"./cache/locomo_{model_dir}_paper"
    os.makedirs(args.out, exist_ok=True)

    builders = {i: load_builder(cache_root, i, args.model) for i in TRAIN + VAL + TEST}
    graphs = {i: G.graph_from_cache(f"conv{i}", b, data[i]['qa']) for i, b in builders.items()}
    print("graphs: " + ", ".join(f"{i}: {g.n} ev, {g.pos_pairs.shape[0]} pos, "
                                 + "/".join(f"{k[:3]} {v.shape[1]}" for k, v in g.edges.items())
                                 + f", sem {g.cos_edges.shape[1]}" for i, g in graphs.items()), flush=True)

    models = {'cosine': None}
    for kind in ('gcn', 'gat'):
        models[kind], info = G.train(kind, [graphs[i] for i in TRAIN], [graphs[i] for i in VAL], seed=args.seed)
        torch.save(models[kind].state_dict(), os.path.join(args.out, f"{kind}_seed{args.seed}.pt"))
        print(f"{kind}: best val AUC {info['best_val_auc']:.4f} after {info['epochs_run']} epochs", flush=True)

    # stage 1 + new edges per test conversation
    stage1, new_edges = [], {}
    for arm, m in models.items():
        for i in TEST:
            g = graphs[i]
            z = G.embed(m, g)
            if m is None:
                pairs = g.cos_edges.T
            else:
                pairs = G.new_semantic_pairs(z, g)
            w = (z[pairs[:, 0]] * z[pairs[:, 1]]).sum(-1).detach().numpy()
            new_edges[(arm, i)] = (pairs.tolist(), w.tolist())
            stage1.append({'arm': arm, 'conv': i, **G.edge_quality(z, g, pairs)})
    json.dump(stage1, open(os.path.join(args.out, 'stage1.json'), 'w'), indent=1)

    # contexts per arm (stage 2) + zero-change check
    evaluator = Evaluator(llm_controller=builders[TEST[0]].llm_controller, use_llm_judge=True)
    rows_file = os.path.join(args.out, 'answers.jsonl')
    done = set()
    if os.path.exists(rows_file):
        for line in open(rows_file):
            r = json.loads(line)
            done.add((r['arm'], r['conv'], r['qi']))
    llm = builders[TEST[0]].llm_controller.llm if not args.no_qa else None

    for i in TEST:
        qas = [(qi, q) for qi, q in enumerate(data[i]['qa']) if q.get('category') != 5]
        untouched = PaperQueryEngine(builders[i].trg, builders[i].node_index)
        reference = {qi: untouched.query(q['question'])[1] for qi, q in qas}
        for arm in ARMS:
            b = load_builder(cache_root, i, args.model)       # fresh copy per arm
            pairs, w = new_edges[(arm, i)]
            replace_semantic(b, graphs[i], pairs, w)
            engine = PaperQueryEngine(b.trg, b.node_index)
            contexts = {qi: engine.query(q['question'])[1] for qi, q in qas}
            if arm == 'cosine':
                same = sum(contexts[qi] == reference[qi] for qi, _ in qas)
                print(f"zero-change check conv {i}: {same}/{len(qas)} contexts identical", flush=True)

            def work(item):
                qi, q = item
                ctx = contexts[qi]
                row = {'arm': arm, 'conv': i, 'qi': qi, 'category': q['category'], 'question': q['question'],
                       'gold': str(q.get('answer', q.get('adversarial_answer', ''))),
                       'evidence_recall': evidence_recall(ctx, q.get('evidence')),
                       'context_same_as_cosine_rule': ctx == reference[qi]}
                if llm is not None:
                    try:
                        pred = llm.get_completion(LOCOMO_FREEFORM_PROMPT.format(context=ctx, question=q['question']),
                                                  response_format={"type": "text"}, temperature=0.0).strip()
                    except Exception as e:
                        pred = f"ERROR: {e}"
                    ev = evaluator.evaluate_answer(q['question'], row['gold'], pred, question_category=q['category'])
                    row.update({'prediction': pred, 'judge': ev.get('llm_judge_score', 0.0),
                                'f1': (ev.get('metrics') or {}).get('f1')})
                return row

            todo = [(qi, q) for qi, q in qas if (arm, i, qi) not in done]
            with ThreadPoolExecutor(max_workers=args.workers) as pool, open(rows_file, 'a') as f:
                for row in pool.map(work, todo):
                    f.write(json.dumps(row) + "\n")
                    f.flush()
            print(f"conv {i} {arm}: {len(todo)} questions done", flush=True)
    summarize(rows_file)


def summarize(rows_file):
    rows = [json.loads(l) for l in open(rows_file)]
    by = {(r['arm'], r['conv'], r['qi']): r for r in rows}
    keys = sorted({(c, q) for a, c, q in by if a == 'cosine'})
    print(f"\nTest conversations 7-9, {len(keys)} questions (categories 1-4)")
    print(f"{'arm':8s} {'evid. recall':>12s} {'judge':>7s} {'Δ judge':>8s} {'95% CI':>18s} {'W/L/T':>12s} {'errors':>6s}  verdict")
    base = np.array([by[('cosine',) + k].get('judge', np.nan) for k in keys], float)
    for arm in ARMS:
        if not all((arm,) + k in by for k in keys):
            print(f"{arm:8s} incomplete")
            continue
        rs = [by[(arm,) + k] for k in keys]
        rec = np.nanmean([r['evidence_recall'] for r in rs if r['evidence_recall'] is not None])
        if 'judge' not in rs[0]:
            print(f"{arm:8s} {rec:12.3f}   (no QA)")
            continue
        j = np.array([r['judge'] for r in rs], float)
        err = sum(str(r.get('prediction', '')).startswith('ERROR') for r in rs)
        if arm == 'cosine':
            print(f"{arm:8s} {rec:12.3f} {j.mean():7.3f} {'':>8s} {'':>18s} {'':>12s} {err:6d}  (baseline)")
            continue
        d = j - base
        lo, hi = paired_bootstrap(d)
        wlt = f"{(d > 0).sum()}/{(d < 0).sum()}/{(d == 0).sum()}"
        verdict = "PASS" if d.mean() >= 0.02 and lo > 0 else "fail"
        print(f"{arm:8s} {rec:12.3f} {j.mean():7.3f} {d.mean():+8.3f} [{lo:+.3f}, {hi:+.3f}] {wlt:>12s} {err:6d}  {verdict}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('proxy')
    p.add_argument('--dataset', default='data/locomo10.json')
    p.add_argument('--kinds', nargs='+', default=['gcn', 'gat'])
    p.add_argument('--seeds', type=int, nargs='+', default=[0])
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--out', default='results/gnn_semantic_edges')
    p.add_argument('--random-negatives', action='store_true', help='only random negatives (first proxy run)')
    p.add_argument('--select-from', choices=['per_node', 'candidates', 'all'], default='per_node')
    p.add_argument('--tag', default='')
    c = sub.add_parser('cache')
    c.add_argument('--dataset', default='data/locomo10.json')
    c.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct')
    c.add_argument('--seed', type=int, default=0)
    c.add_argument('--workers', type=int, default=1, help='parallel QA requests (1: the GPU drops off the bus under parallel load, Xid 79)')
    c.add_argument('--threads', type=int, default=8)
    c.add_argument('--epochs', type=int, default=None)
    c.add_argument('--no-qa', action='store_true', help='stages 1-2 only (no LLM calls)')
    c.add_argument('--out', default='results/gnn_semantic_edges/cache_test')
    s_ = sub.add_parser('summary')
    s_.add_argument('rows_file')
    args = ap.parse_args()
    if args.cmd == 'summary':
        return summarize(args.rows_file)
    torch.set_num_threads(args.threads)
    if args.epochs:
        G.GNN_PARAMS['epochs'] = args.epochs
    if args.cmd == 'proxy':
        G.GNN_PARAMS['hard_negatives'] = not args.random_negatives
        G.GNN_PARAMS['select_from'] = args.select_from
        proxy(args)
    elif args.cmd == 'cache':
        cache_test(args)


if __name__ == '__main__':
    main()
