#!/usr/bin/env python3
"""Contexts for the QA stage of the thorough GNN test (docs/gnn-semantic-edges.md): stock paper mode and the P3 arms
(anchors + beam) with MLP / GCN / GAT, seed 0. CPU only. Each context must have the hash stored by gnn_thorough.py.

    CUDA_VISIBLE_DEVICES= python scripts/gnn_qa_prompts.py make --test 0 --kind gcn     # kind stock|mlp|gcn|gat
    python scripts/gnn_qa_prompts.py merge                                              # -> qa/prompts.jsonl
"""
import argparse, glob, hashlib, json, os, sys
import numpy as np
import torch
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
import gnn_thorough as T
from gnn_semantic_edges import LOCOMO_FREEFORM_PROMPT
from memory import gnn_edges as G

THOROUGH, OUT = 'results/gnn_semantic_edges/thorough', 'results/gnn_semantic_edges/qa'


def make(i, kind):
    torch.set_num_threads(1)
    data = json.load(open('data/locomo10.json'))
    val = [(i + 1) % 10, (i + 2) % 10]
    tr = [c for c in range(10) if c != i and c not in val]
    b = T.load_builder(T.ROOT, i, T.MODEL)
    g = G.graph_from_cache(f'conv{i}', b, data[i]['qa'])
    qs, e = g.extra['questions'], T.Engine(b, {})
    if kind != 'stock':
        load = lambda c: G.graph_from_cache(f'conv{c}', T.load_builder(T.ROOT, c, T.MODEL), data[c]['qa'])
        model, info = G.train(kind, [load(c) for c in tr], [load(c) for c in val], seed=0, log=lambda *_: None)
        model.load_state_dict(info['best_q_state'])
        order = [e.event_row[n] for n in g.extra['event_ids']]
        with torch.no_grad():
            qz = model.encode_questions(g.q_emb)
        e.anchor = e.beam = (G.embed(model, g).numpy()[np.argsort(order)],
                             {q['question']: v.numpy() for q, v in zip(qs, qz)})
    saved = json.load(open(f'{THOROUGH}/fold{i}_seed0.json'))['rows']
    want = {r['q']: r for r in saved if (r['arm'], r['kind']) == (('stock', 'minilm') if kind == 'stock' else ('P3', kind))}
    rows, match = [], 0
    for k, q in enumerate(qs):
        c = e.query(q['question'])[1]
        match += hashlib.md5(c.encode()).hexdigest() == want[k]['ctx']
        rows.append({'id': f'{kind}/{i}/{k}', 'arm': kind, 'conv': i, 'q': k, 'category': q['category'],
                     'question': q['question'], 'gold': str(q.get('answer', '')), 'recall': want[k]['recall'],
                     'prompt': LOCOMO_FREEFORM_PROMPT.format(context=c, question=q['question'])})
    print(f'{kind} conv {i}: {match}/{len(qs)} contexts match the retrieval test', flush=True)
    if match != len(qs):
        sys.exit('mismatch, not written')
    os.makedirs(f'{OUT}/parts', exist_ok=True)
    with open(f'{OUT}/parts/{kind}_{i}.jsonl', 'w') as f:
        f.writelines(json.dumps(r) + '\n' for r in rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['make', 'merge'])
    ap.add_argument('--test', type=int)
    ap.add_argument('--kind')
    a = ap.parse_args()
    if a.cmd == 'make':
        make(a.test, a.kind)
    else:
        parts = sorted(glob.glob(f'{OUT}/parts/*.jsonl'))
        rows = [l for p in parts for l in open(p)]
        open(f'{OUT}/prompts.jsonl', 'w').writelines(rows)
        print(f'{len(parts)} parts, {len(rows)} prompts, {sum(map(len, rows)) / 1e6:.1f} MB, '
              f'{sum(not json.loads(r)["gold"] for r in rows)} without a gold answer')
