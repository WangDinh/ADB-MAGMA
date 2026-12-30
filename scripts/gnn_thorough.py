#!/usr/bin/env python3
"""Thorough GNN test on paper mode: where a GNN can matter, 10-fold, 3 seeds, MLP control. CPU only, no LLM.
Rule and results: docs/gnn-semantic-edges.md, "Thorough GNN test".

    CUDA_VISIBLE_DEVICES= python scripts/gnn_thorough.py fold --test 0     # one test conversation; run several at once
    python scripts/gnn_thorough.py summary
"""
import argparse, copy, glob, hashlib, json, os, sys, time
import numpy as np
import torch
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
from memory import gnn_edges as G
from memory import paper_mode as PM
from gnn_semantic_edges import load_builder, replace_semantic, evidence_recall

ROOT = './cache/locomo_Qwen_Qwen2_5_7B_Instruct_paper'
MODEL = 'Qwen/Qwen2.5-7B-Instruct'
KINDS = ['mlp', 'gcn', 'gat']
STOCK_WEIGHTS = copy.deepcopy(PM.INTENT_EDGE_WEIGHTS)
RAISED_WEIGHTS = {i: {**w, 'SEMANTIC': max(w.values())} for i, w in STOCK_WEIGHTS.items()}


class Engine(PM.PaperQueryEngine):
    """PaperQueryEngine whose vector anchors and beam similarity can use other embeddings. The keyword and time lists
    and the question embeddings do not depend on the arm and are computed once (`memo`)."""

    def __init__(self, builder, memo):
        super().__init__(builder.trg, builder.node_index)
        self.stock_emb, self.memo = self.event_emb, memo
        self.anchor = self.beam = None      # (event embeddings, {question: embedding}) or None = MiniLM
        for obj, name in ((self.base, '_keyword_search'), (self, '_time_ranked'), (self, '_encode_query')):
            self._memoize(obj, name)

    def _memoize(self, obj, name):
        fn = getattr(obj, name)
        def cached(question):
            key = (name, question)
            if key not in self.memo:
                self.memo[key] = fn(question)
            return self.memo[key]
        setattr(obj, name, cached)

    def _using(self, override, question, q, fn):
        if override is None:
            return fn(q)
        self.event_emb = override[0]
        try:
            return fn(override[1][question])
        finally:
            self.event_emb = self.stock_emb

    def _anchors(self, question, q):
        self._question = question
        return self._using(self.anchor, question, q, lambda v: super(Engine, self)._anchors(question, v))

    def _beam_search(self, anchors, q, intent):
        return self._using(self.beam, self._question, q, lambda v: super(Engine, self)._beam_search(anchors, v, intent))


def causal_candidates(builder, event_ids):
    """{event: set of candidate cause events} the slow path would show the LLM."""
    pb = PM.PaperMemoryBuilder.__new__(PM.PaperMemoryBuilder)
    pb.trg, pb.params = builder.trg, PM.PAPER_PARAMS
    return {e: {n.node_id for n in pb._causal_candidates(e)} for e in event_ids}


def fold(args):
    torch.set_num_threads(args.threads)
    t0, i = time.time(), args.test
    data = json.load(open('data/locomo10.json'))
    builders = {c: load_builder(ROOT, c, MODEL) for c in range(10)}
    graphs = {c: G.graph_from_cache(f'conv{c}', b, data[c]['qa']) for c, b in builders.items()}
    val = [(i + 1) % 10, (i + 2) % 10]
    tr = [c for c in range(10) if c != i and c not in val]
    g, b = graphs[i], builders[i]
    qs = g.extra['questions']
    print(f"fold {i}: loaded in {time.time() - t0:.0f} s, {len(qs)} questions", flush=True)

    memo, rows, extra = {}, [], []
    untouched = PM.PaperQueryEngine(b.trg, b.node_index)
    reference = [untouched.query(q['question'])[1] for q in qs]
    cos_pairs = [tuple(p) for p in g.cos_edges.T.tolist()]
    order = [untouched.event_row[e] for e in g.extra['event_ids']]          # graph node k -> engine row
    base_cand = causal_candidates(b, g.extra['event_ids'])

    def run(arm, kind, seed, pairs=None, anchor=None, beam=None, raised=False):
        if pairs is not None:
            replace_semantic(b, g, pairs, [1.0] * len(pairs))
        PM.INTENT_EDGE_WEIGHTS = RAISED_WEIGHTS if raised else STOCK_WEIGHTS
        e = Engine(b, memo)
        e.anchor, e.beam = anchor, beam
        ctx = [e.query(q['question'])[1] for q in qs]
        PM.INTENT_EDGE_WEIGHTS = STOCK_WEIGHTS
        for k, (q, c) in enumerate(zip(qs, ctx)):
            rows.append({'arm': arm, 'kind': kind, 'seed': seed, 'conv': i, 'q': k, 'category': q['category'],
                         'recall': evidence_recall(c, q['evidence']), 'same': c == reference[k],
                         'ctx': hashlib.md5(c.encode()).hexdigest()})
        return ctx

    def raw_recall(z, qz, kind, seed):
        top = torch.topk(qz @ z.T, 15, dim=1).indices
        r = [len(set(ev) & set(t.tolist())) / len(ev) for ev, t in zip(g.q_evidence, top)]
        extra.append({'what': 'raw_recall15', 'kind': kind, 'seed': seed, 'conv': i, 'n': len(r), 'value': float(np.mean(r))})

    # MiniLM through the harness (edges deleted and re-added, embeddings passed in explicitly) = zero-change check
    as_engine = lambda z: z.numpy()[np.argsort(order)]
    stock = (untouched.event_emb, {q['question']: untouched._encode_query(q['question']) for q in qs})
    ctx = run('stock', 'minilm', -1, pairs=cos_pairs, anchor=stock, beam=stock)
    same = sum(a == c for a, c in zip(ctx, reference))
    print(f"fold {i}: zero-change check {same}/{len(qs)} contexts identical", flush=True)
    if same != len(qs):
        sys.exit("zero-change check failed")
    run('P4', 'minilm', -1, raised=True)
    raw_recall(g.x, g.q_emb, 'minilm', -1)

    for kind in KINDS:
        for seed in args.seeds:
            t1 = time.time()
            model, info = G.train(kind, [graphs[c] for c in tr], [graphs[c] for c in val], seed=seed, log=lambda *_: None)
            z_edge = G.embed(model, g)
            model.load_state_dict(info['best_q_state'])
            z = G.embed(model, g)
            with torch.no_grad():
                qz = model.encode_questions(g.q_emb)
            raw_recall(z, qz, kind, seed)
            enc = (as_engine(z), {q['question']: v.numpy() for q, v in zip(qs, qz)})
            pairs = [tuple(p) for p in G.new_semantic_pairs(z_edge, g).tolist()]
            run('P2', kind, seed, pairs=cos_pairs, anchor=enc)
            run('P3', kind, seed, anchor=enc, beam=enc)
            run('P1', kind, seed, pairs=pairs)
            run('P4', kind, seed, raised=True)
            cand = causal_candidates(b, g.extra['event_ids'])
            extra.append({'what': 'causal_candidates_changed', 'kind': kind, 'seed': seed, 'conv': i, 'n': len(cand),
                          'value': float(np.mean([cand[e] != base_cand[e] for e in cand]))})
            print(f"fold {i} {kind} seed {seed}: val AUC {info['best_val_auc']:.3f}, val recall@20 "
                  f"{info['best_val_q']:.3f}, {info['epochs_run']} epochs, {time.time() - t1:.0f} s", flush=True)
    os.makedirs(args.out, exist_ok=True)
    json.dump({'rows': rows, 'extra': extra}, open(f"{args.out}/fold{i}_seed{'-'.join(map(str, args.seeds))}.json", 'w'))
    print(f"fold {i} finished in {time.time() - t0:.0f} s", flush=True)


def boot(d, conv, level, n=10000, seed=0):
    """Interval for the mean of d, resampling whole conversations."""
    rng, cs = np.random.default_rng(seed), np.unique(conv)
    s, m = np.array([d[conv == c].sum() for c in cs]), np.array([(conv == c).sum() for c in cs])
    idx = rng.integers(0, len(cs), (n, len(cs)))
    x = s[idx].sum(1) / m[idx].sum(1)
    return np.percentile(x, [50 - level / 2, 50 + level / 2])


def summary(args):
    files = sorted(glob.glob(f'{args.out}/fold*.json'))
    parts = [json.load(open(f)) for f in files]
    rows, extra = [r for p in parts for r in p['rows']], [r for p in parts for r in p['extra']]
    cells = {}
    for r in rows:
        cells.setdefault((r['arm'], r['kind']), {}).setdefault((r['conv'], r['q']), {})[r['seed']] = r
    keys = sorted(cells['stock', 'minilm'])
    conv = np.array([k[0] for k in keys])
    cat = np.array([cells['stock', 'minilm'][k][-1]['category'] for k in keys])
    M = {a: np.array([np.mean([r['recall'] for r in c[k].values()]) for k in keys]) for a, c in cells.items()}
    base = M['stock', 'minilm']
    print(f"{len(files)} result files, {len(keys)} questions, stock paper mode recall {base.mean():.4f}, zero-change "
          f"{sum(c[-1]['same'] for c in cells['stock', 'minilm'].values())}/{len(keys)}")
    fmt = lambda d: "{:+.4f} [{:+.4f}, {:+.4f}]".format(d.mean(), *boot(d, conv, 99))
    print(f"\n{'arm':10s} {'recall':>7s}  {'vs stock, 99% CI':27s} {'W/L':>9s} {'ctx same':>8s} {'per seed':22s} "
          f"{'vs MLP, 99% CI':27s} verdict")
    for a in sorted(M):
        if a[0] == 'stock':
            continue
        d, c = M[a] - base, cells[a]
        seeds = sorted(next(iter(c.values())))
        per = ' '.join(f"{np.mean([c[k][s]['recall'] for k in keys]) - base.mean():+.3f}" for s in seeds)
        same = np.mean([r['same'] for v in c.values() for r in v.values()])
        gnn = a[1] in ('gcn', 'gat')
        verdict = ''
        if gnn and a[0] != 'P1':
            ok = d.mean() >= 0.02 and boot(d, conv, 99)[0] > 0
            controls = [M[a[0], 'mlp']] + ([M['P4', 'minilm']] if a[0] == 'P4' else [])
            graph = all(boot(M[a] - m, conv, 99)[0] > 0 for m in controls)
            verdict = ('PASS' if ok else 'fail') + (', graph helps' if graph else ', graph not shown to help')
        print(f"{a[0] + ' ' + a[1]:10s} {M[a].mean():7.4f}  {fmt(d):27s} {(d > 1e-9).sum():4d}/{(d < -1e-9).sum():<4d} "
              f"{same:8.3f} {per:22s} {fmt(M[a] - M[a[0], 'mlp']) if gnn else '':27s} {verdict}")
    print("\nrecall by category (1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop); n = "
          + ', '.join(f"{c}: {(cat == c).sum()}" for c in (1, 2, 3, 4)))
    for a in sorted(M):
        print(f"{a[0] + ' ' + a[1]:13s} " + '  '.join(f"{M[a][cat == c].mean():.3f}" for c in (1, 2, 3, 4)))
    print()
    for what in ('raw_recall15', 'causal_candidates_changed'):
        for kind in ['minilm'] + KINDS:
            r = [x for x in extra if x['what'] == what and x['kind'] == kind]
            if r:
                print(f"{what} {kind}: {np.average([x['value'] for x in r], weights=[x['n'] for x in r]):.4f}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('fold')
    f.add_argument('--test', type=int, required=True)
    f.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    f.add_argument('--threads', type=int, default=1)
    s = sub.add_parser('summary')
    for x in (f, s):
        x.add_argument('--out', default='results/gnn_semantic_edges/thorough')
    a = ap.parse_args()
    fold(a) if a.cmd == 'fold' else summary(a)
