"""GNN link prediction for MAGMA's SEMANTIC view (GCN / GAT). See docs/gnn-semantic-edges.md.

A conversation is a `ConvGraph`: one node per event (turn), MiniLM features, typed input edges (a wide cosine
candidate set plus the graph's other views), and LoCoMo evidence labels. A GNN encoder maps the features to new
embeddings; pairs are scored by cosine of those embeddings; the top-scoring candidate pairs become the new
SEMANTIC edges, keeping the same number of edges as the original cosine rule.

Two ways to get a ConvGraph:
- `graph_from_cache(builder, qa)`: a built paper-mode memory (LLM-extracted content, all four views).
- `graph_from_raw_turns(conv, qa, encoder)`: raw turn text + MiniLM + temporal chain only (no LLM; proxy check).
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EDGE_TYPES = ["CANDIDATE", "TEMPORAL", "CAUSAL", "ENTITY"]

GNN_PARAMS = {
    'candidates': 20,        # cosine neighbours per event in the input graph (and the pool for new edges)
    'hidden': 256,
    'out': 384,
    'heads': 4,              # GAT
    'dropout': 0.2,
    'lr': 1e-3,
    'weight_decay': 1e-4,
    'epochs': 200,
    'patience': 20,          # early stopping on validation pair AUC
    'neg_per_pos': 5,
    'hard_negatives': True,   # draw half the negatives from the candidate pool (the pairs edge choice ranks)
    'select_from': 'per_node',    # 'per_node': each node's top-5 pairs by score (like the cosine rule), trimmed
                                  # to the original edge count; 'all' / 'candidates': global top-N (piles edges
                                  # on hub nodes; worse, see docs/gnn-semantic-edges.md "Proxy check")
    'q_loss_weight': 1.0,
    'semantic_threshold': 0.6,   # the original cosine rule (PAPER_PARAMS), for the baseline edges
    'semantic_max_neighbors': 5,
}


def parse_evidence(evidence: Sequence) -> List[str]:
    """LoCoMo evidence entries, split on ';' / ',' / spaces (a few entries hold several ids)."""
    ids = []
    for e in evidence or []:
        if isinstance(e, str):
            ids += [t for t in re.split(r"[;,\s]+", e) if re.fullmatch(r"D\d+:\d+", t)]
    return ids


@dataclass
class ConvGraph:
    name: str
    dia_ids: List[str]                    # node i <-> LoCoMo turn id
    x: torch.Tensor                       # (N, d) MiniLM features, L2-normalised
    edges: Dict[str, torch.Tensor]        # type -> (2, E) undirected pairs i<j
    pos_pairs: torch.Tensor               # (P, 2) co-evidence pairs i<j
    q_emb: torch.Tensor                   # (Q, d) question embeddings, L2-normalised
    q_evidence: List[List[int]]           # evidence node indices per question
    cos_edges: torch.Tensor = None        # (2, E0) the original cosine-rule SEMANTIC edges
    extra: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.x.shape[0]


# ----------------------------------------------------------------------------------------------- construction

def _norm(a: np.ndarray) -> np.ndarray:
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)


def knn_pairs(x: np.ndarray, k: int) -> np.ndarray:
    """Undirected pairs (i<j) where j is among i's k most similar nodes or vice versa."""
    sims = x @ x.T
    np.fill_diagonal(sims, -np.inf)
    nn_idx = np.argsort(-sims, axis=1)[:, :k]
    pairs = {(min(i, j), max(i, j)) for i in range(len(x)) for j in nn_idx[i]}
    return np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)


def cosine_rule_pairs(x: np.ndarray, threshold: float, max_neighbors: int) -> np.ndarray:
    """Same rule as PaperMemoryBuilder._create_semantic_edges."""
    sims = x @ x.T
    seen = set()
    for i in range(len(x)):
        added = 0
        for j in np.argsort(-sims[i]):
            if j == i:
                continue
            if sims[i, j] <= threshold or added >= max_neighbors:
                break
            added += 1
            seen.add((min(i, j), max(i, j)))
    return np.array(sorted(seen), dtype=np.int64).reshape(-1, 2)


def _labels(dia_ids: List[str], qa: list, encoder) -> Tuple[np.ndarray, np.ndarray, List[List[int]], List[dict]]:
    row = {d: i for i, d in enumerate(dia_ids)}
    pos, q_text, q_ev, q_meta = set(), [], [], []
    for q in qa:
        if q.get('category') == 5:
            continue
        ev = sorted({row[e] for e in parse_evidence(q.get('evidence')) if e in row})
        if not ev:
            continue
        q_text.append(q['question'])
        q_ev.append(ev)
        q_meta.append(q)
        pos.update(itertools.combinations(ev, 2))
    q_emb = _norm(np.asarray(encoder.encode(q_text), dtype=np.float32)) if q_text else np.zeros((0, 384), np.float32)
    return np.array(sorted(pos), dtype=np.int64).reshape(-1, 2), q_emb, q_ev, q_meta


def graph_from_raw_turns(name: str, conversation: dict, qa: list, encoder, p: dict = GNN_PARAMS) -> ConvGraph:
    turns = []
    for key in sorted((k for k in conversation if re.fullmatch(r"session_\d+", k)), key=lambda k: int(k.split('_')[1])):
        turns += conversation[key]
    dia_ids = [t['dia_id'] for t in turns]
    x = _norm(np.asarray(encoder.encode([f"{t['speaker']}: {t['text']}" for t in turns]), dtype=np.float32))
    temporal = np.array([(i, i + 1) for i in range(len(turns) - 1)], dtype=np.int64)
    pos, q_emb, q_ev, q_meta = _labels(dia_ids, qa, encoder)
    return ConvGraph(
        name=name, dia_ids=dia_ids, x=torch.from_numpy(x),
        edges={'CANDIDATE': torch.from_numpy(knn_pairs(x, p['candidates']).T.copy()),
               'TEMPORAL': torch.from_numpy(temporal.T.copy())},
        pos_pairs=torch.from_numpy(pos), q_emb=torch.from_numpy(q_emb), q_evidence=q_ev,
        cos_edges=torch.from_numpy(cosine_rule_pairs(x, p['semantic_threshold'], p['semantic_max_neighbors']).T.copy()),
        extra={'questions': q_meta})


def graph_from_cache(name: str, builder, qa: list, p: dict = GNN_PARAMS) -> ConvGraph:
    """ConvGraph from a built paper-mode memory. Entity edges = events mentioning the same entity node."""
    from memory.graph_db import NodeType, LinkType
    g = builder.trg.graph_db
    events = sorted((nid for nid, n in g.nodes.items() if n.node_type == NodeType.EVENT and n.embedding_vector),
                    key=lambda nid: g.get_node(nid).timestamp)
    row = {nid: i for i, nid in enumerate(events)}
    dia_ids = [g.get_node(nid).attributes.get('dia_id', nid) for nid in events]
    x = _norm(np.array([g.get_node(nid).embedding_vector for nid in events], dtype=np.float32))
    by_type = {t: set() for t in ("TEMPORAL", "CAUSAL", "SEMANTIC")}
    entity_members: Dict[str, set] = {}
    for link in g.links.values():
        s, t = link.source_node_id, link.target_node_id
        lt = link.link_type.value
        if lt == "ENTITY":
            ent, ev = (s, t) if s not in row else (t, s)
            if ev in row:
                entity_members.setdefault(ent, set()).add(row[ev])
        elif s in row and t in row and lt in by_type:
            by_type[lt].add((min(row[s], row[t]), max(row[s], row[t])))
    entity_pairs = set()
    for members in entity_members.values():
        if len(members) <= 30:   # skip hub entities (speaker names) that would link almost everything
            entity_pairs.update(itertools.combinations(sorted(members), 2))
    pos, q_emb, q_ev, q_meta = _labels(dia_ids, qa, builder.trg.encoder)
    as_t = lambda s: torch.tensor(sorted(s), dtype=torch.long).reshape(-1, 2).T.contiguous()
    return ConvGraph(
        name=name, dia_ids=dia_ids, x=torch.from_numpy(x),
        edges={'CANDIDATE': torch.from_numpy(knn_pairs(x, p['candidates']).T.copy()),
               'TEMPORAL': as_t(by_type['TEMPORAL']), 'CAUSAL': as_t(by_type['CAUSAL']), 'ENTITY': as_t(entity_pairs)},
        pos_pairs=torch.from_numpy(pos), q_emb=torch.from_numpy(q_emb), q_evidence=q_ev,
        cos_edges=as_t(by_type['SEMANTIC']),
        extra={'questions': q_meta, 'event_ids': events})


def message_graph(cg: ConvGraph) -> Tuple[torch.Tensor, torch.Tensor]:
    """Directed edge_index (both directions) over all input edge types, edge_attr = [one-hot type, cosine]."""
    idx, attr = [], []
    for t, e in cg.edges.items():
        if e.numel() == 0:
            continue
        both = torch.cat([e, e.flip(0)], dim=1)
        cos = (cg.x[both[0]] * cg.x[both[1]]).sum(-1, keepdim=True)
        onehot = torch.zeros(both.shape[1], len(EDGE_TYPES))
        onehot[:, EDGE_TYPES.index(t)] = 1
        idx.append(both)
        attr.append(torch.cat([onehot, cos], dim=1))
    return torch.cat(idx, dim=1), torch.cat(attr, dim=0)


# ----------------------------------------------------------------------------------------------- model

class EdgeGNN(nn.Module):
    """2-layer GCN or GAT encoder with a residual to the input; pair score = scaled cosine.
    kind 'mlp' is the same model without message passing (control: supervision without the graph)."""

    def __init__(self, kind: str, in_dim: int = 384, p: dict = GNN_PARAMS):
        super().__init__()
        from torch_geometric.nn import GCNConv, GATConv
        self.kind = kind
        h, out, heads, edim = p['hidden'], p['out'], p['heads'], len(EDGE_TYPES) + 1
        if kind == 'gcn':
            self.conv1, self.conv2 = GCNConv(in_dim, h), GCNConv(h, out)
        elif kind == 'gat':
            self.conv1 = GATConv(in_dim, h // heads, heads=heads, edge_dim=edim)
            self.conv2 = GATConv(h, out, heads=1, edge_dim=edim)
        elif kind == 'mlp':
            self.conv1, self.conv2 = nn.Linear(in_dim, h), nn.Linear(h, out)
        else:
            raise ValueError(kind)
        self.skip = nn.Identity() if in_dim == out else nn.Linear(in_dim, out, bias=False)
        self.q_map = nn.Linear(in_dim, out, bias=False)   # question encoder head (residual)
        nn.init.zeros_(self.q_map.weight)
        self.logit_scale = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))
        self.bias = nn.Parameter(torch.tensor(-5.0))
        self.drop = p['dropout']

    def _conv(self, conv, x, ei, ea):
        if self.kind == 'mlp':
            return conv(x)
        return conv(x, ei) if self.kind == 'gcn' else conv(x, ei, edge_attr=ea)

    def forward(self, x, ei, ea):
        h = F.elu(self._conv(self.conv1, x, ei, ea))
        h = F.dropout(h, self.drop, self.training)
        h = self._conv(self.conv2, h, ei, ea)
        return F.normalize(self.skip(x) + h, dim=-1)

    def encode_questions(self, q):
        return F.normalize(self.skip(q) + self.q_map(q), dim=-1)

    def pair_logits(self, z, pairs):
        return self.logit_scale.exp() * (z[pairs[:, 0]] * z[pairs[:, 1]]).sum(-1) + self.bias


# ----------------------------------------------------------------------------------------------- training / eval

def sample_negatives(n: int, k: int, exclude: set, gen: torch.Generator) -> torch.Tensor:
    out = []
    while len(out) < k:
        a, b = torch.randint(0, n, (2,), generator=gen).tolist()
        if a != b and (min(a, b), max(a, b)) not in exclude:
            out.append((min(a, b), max(a, b)))
    return torch.tensor(out, dtype=torch.long).reshape(-1, 2)


def auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """P(score(pos) > score(neg)), ties half."""
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return float('nan')
    allv = np.concatenate([pos_scores, neg_scores])
    ranks = allv.argsort().argsort().astype(np.float64) + 1
    # average ranks for ties
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / counts)[inv]
    rp = ranks[:len(pos_scores)].sum()
    return float((rp - len(pos_scores) * (len(pos_scores) + 1) / 2) / (len(pos_scores) * len(neg_scores)))


def fixed_negatives(cg: ConvGraph, per_pos: int = 20, seed: int = 123) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    excl = {tuple(p) for p in cg.pos_pairs.tolist()}
    return sample_negatives(cg.n, max(1, len(cg.pos_pairs)) * per_pos, excl, gen)


def pair_auc(z: torch.Tensor, cg: ConvGraph, negs: torch.Tensor) -> float:
    with torch.no_grad():
        s = lambda pr: (z[pr[:, 0]] * z[pr[:, 1]]).sum(-1).numpy()
        return auc(s(cg.pos_pairs), s(negs))


def question_recall(model: EdgeGNN, z: torch.Tensor, cg: ConvGraph, k: int = 20) -> float:
    """Mean share of a question's evidence among its k best-scoring events."""
    top = torch.topk(model.encode_questions(cg.q_emb) @ z.T, k, dim=1).indices.tolist()
    return float(np.mean([len(set(ev) & set(t)) / len(ev) for ev, t in zip(cg.q_evidence, top)]))


def train(kind: str, train_graphs: List[ConvGraph], val_graphs: List[ConvGraph], seed: int = 0,
          p: dict = GNN_PARAMS, log=print) -> Tuple[EdgeGNN, dict]:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = EdgeGNN(kind, train_graphs[0].x.shape[1], p)
    opt = torch.optim.Adam(model.parameters(), lr=p['lr'], weight_decay=p['weight_decay'])
    mg = {id(g): message_graph(g) for g in train_graphs + val_graphs}
    val_negs = {id(g): fixed_negatives(g) for g in val_graphs}
    best, best_state, bad, history = -1.0, None, 0, []
    best_q, best_q_state, bad_q = -1.0, None, 0      # second selection, for retrieval: question recall@20
    for epoch in range(p['epochs']):
        model.train()
        total = 0.0
        for g in train_graphs:
            ei, ea = mg[id(g)]
            z = model(g.x, ei, ea)
            loss = torch.tensor(0.0)
            if len(g.pos_pairs):
                excl = {tuple(x) for x in g.pos_pairs.tolist()}
                k = len(g.pos_pairs) * p['neg_per_pos']
                if p['hard_negatives']:
                    pool = g.edges['CANDIDATE'].T
                    pick = pool[torch.randint(0, pool.shape[0], (k,), generator=gen)]
                    pick = torch.stack([t for t in pick if (int(t[0]), int(t[1])) not in excl]) if len(pick) else pick
                    negs = torch.cat([pick[: k // 2], sample_negatives(g.n, k - k // 2, excl, gen)])
                else:
                    negs = sample_negatives(g.n, k, excl, gen)
                logits = model.pair_logits(z, torch.cat([g.pos_pairs, negs]))
                labels = torch.cat([torch.ones(len(g.pos_pairs)), torch.zeros(len(negs))])
                loss = loss + F.binary_cross_entropy_with_logits(logits, labels)
            if len(g.q_evidence):
                qz = model.encode_questions(g.q_emb)
                sims = model.logit_scale.exp() * qz @ z.T                     # (Q, N)
                mask = torch.zeros_like(sims, dtype=torch.bool)
                for qi, ev in enumerate(g.q_evidence):
                    mask[qi, ev] = True
                lse_all = torch.logsumexp(sims, dim=1)
                lse_pos = torch.logsumexp(sims.masked_fill(~mask, float('-inf')), dim=1)
                loss = loss + p['q_loss_weight'] * (lse_all - lse_pos).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss)
        model.eval()
        with torch.no_grad():
            zs = [model(g.x, *mg[id(g)]) for g in val_graphs]
            vals = [pair_auc(z, g, val_negs[id(g)]) for z, g in zip(zs, val_graphs)]
            vq = float(np.mean([question_recall(model, z, g) for z, g in zip(zs, val_graphs)]))
        v = float(np.nanmean(vals))
        history.append((epoch, total / len(train_graphs), v))
        if v > best + 1e-4:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
        if vq > best_q + 1e-4:
            best_q, bad_q = vq, 0
            best_q_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad_q += 1
        if min(bad, bad_q) >= p['patience']:
            break
        if epoch % 10 == 0:
            log(f"  [{kind} seed {seed}] epoch {epoch:3d} loss {total / len(train_graphs):.4f} val AUC {v:.4f}")
    model.load_state_dict(best_state)
    model.eval()
    return model, {'best_val_auc': best, 'best_val_q': best_q, 'best_q_state': best_q_state,
                   'epochs_run': len(history), 'history': history}


def embed(model: Optional[EdgeGNN], cg: ConvGraph) -> torch.Tensor:
    """Node embeddings: the GNN's, or the raw MiniLM features when model is None (cosine baseline)."""
    if model is None:
        return cg.x
    with torch.no_grad():
        return model(cg.x, *message_graph(cg))


def new_semantic_pairs(z: torch.Tensor, cg: ConvGraph, n_edges: Optional[int] = None) -> torch.Tensor:
    """Top-scoring candidate pairs, as many as the original cosine-rule view has (density unchanged)."""
    n_edges = cg.cos_edges.shape[1] if n_edges is None else n_edges
    if GNN_PARAMS['select_from'] == 'per_node':
        with torch.no_grad():
            S = (z @ z.T).clone()
        S.fill_diagonal_(float('-inf'))
        m = GNN_PARAMS['semantic_max_neighbors']
        nbr = torch.topk(S, m, dim=1).indices
        pairs = {}
        for i in range(S.shape[0]):
            for j in nbr[i].tolist():
                pairs[(min(i, j), max(i, j))] = float(S[i, j])
        top = sorted(pairs, key=lambda k: -pairs[k])[:n_edges]
        return torch.tensor(top, dtype=torch.long).reshape(-1, 2)
    if GNN_PARAMS['select_from'] == 'all':
        iu = torch.triu_indices(cg.n, cg.n, offset=1)
        with torch.no_grad():
            s = (z @ z.T)[iu[0], iu[1]]
        top = torch.argsort(s, descending=True)[:n_edges]
        return iu[:, top].T
    cand = cg.edges['CANDIDATE'].T
    with torch.no_grad():
        s = (z[cand[:, 0]] * z[cand[:, 1]]).sum(-1)
    top = torch.argsort(s, descending=True)[:n_edges]
    return cand[top]


def edge_quality(z: torch.Tensor, cg: ConvGraph, edges: torch.Tensor) -> dict:
    """AUC of co-evidence pairs vs fixed random pairs, and share of co-evidence pairs that are direct edges."""
    pos = {tuple(p) for p in cg.pos_pairs.tolist()}
    eset = {tuple(sorted(e)) for e in edges.tolist()}
    return {'auc': pair_auc(z, cg, fixed_negatives(cg)),
            'coevidence_linked': len(pos & eset) / max(1, len(pos)),
            'precision': len(pos & eset) / max(1, len(eset)),
            'n_edges': len(eset), 'n_pos': len(pos)}
