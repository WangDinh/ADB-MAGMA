"""
Paper-faithful MAGMA ("paper mode").

Re-implements the mechanisms described in the ACL 2026 paper that the shipped
pipeline leaves out or stubs (see docs/paper-vs-code-*.md):

- Write side (§3.2, §3.4, Alg. 2-3): one extraction call per turn (App. C.1),
  fast-path insertion with a temporal chain and vector index, semantic edges by
  cosine threshold, abstract ENTITY nodes with REFERS_TO edges, and an
  LLM-driven slow path that infers CAUSAL edges from each event's 2-hop
  neighborhood.
- Query side (§3.3, Eq. 4-7, Alg. 1): WHY/WHEN/ENTITY intent router, RRF over
  vector / keyword / time-window signals, heuristic beam search with
  exp(λ1·w_Tq·1_r + λ2·sim) transitions and decay γ, intent-aware ordering
  (topological sort over causal edges for WHY, chronological otherwise),
  `<t:τ> content <ref:id>` serialization and salience-based budgeting.
- Answering (App. C.2): the adaptive QA prompt, with the per-category
  instruction chosen by the engine's own router instead of gold labels.

Values the paper leaves unspecified are collected in PAPER_PARAMS and
documented in docs/paper-mode.md.
"""

import json
import logging
import math
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from .graph_db import EventNode, Link, LinkType, NodeType
from .memory_builder import MemoryBuilder
from .query_engine import QueryEngine
from .temporal_parser import TemporalParser
from .trg_memory import QueryContext

logger = logging.getLogger(__name__)


PAPER_PARAMS = {
    # Write side
    'semantic_threshold': 0.6,      # θ_sim for SEMANTIC edges (cos > θ)
    'semantic_max_neighbors': 5,    # cap on SEMANTIC edges per event
    'causal_threshold': 0.6,        # δ: keep LLM causal edges with confidence > δ
    'causal_max_candidates': 8,     # earlier events shown to the LLM per target
    'build_workers': 8,             # parallel LLM calls during build
    # Retrieval (Table 6)
    'rrf_k': 60,
    'vector_top_k': 20,
    'keyword_top_k': 20,
    'time_top_k': 20,
    'num_anchors': 10,
    # Traversal (Table 6 / Alg. 1)
    'max_depth': 5,
    'budget': 200,                  # max visited nodes
    'beam_width': 10,
    'neighbors_per_node': 15,       # top transitions considered per expanded node
    'lambda1': 1.0,
    'lambda2': 0.5,                 # Table 6 range 0.3-0.7
    'gamma': 0.8,                   # decay; not given in the paper
    # Linearization
    'full_nodes': 15,               # nodes serialized with full content
}

# w_Tq per intent over edge types; taken from the authors' own (unused)
# implementation of Algorithm 1 in QueryEngine._probabilistic_beam_search.
INTENT_EDGE_WEIGHTS = {
    'WHY': {'CAUSAL': 0.7, 'TEMPORAL': 0.2, 'SEMANTIC': 0.05, 'ENTITY': 0.05},
    'WHEN': {'TEMPORAL': 0.7, 'CAUSAL': 0.1, 'SEMANTIC': 0.1, 'ENTITY': 0.1},
    'ENTITY': {'ENTITY': 0.6, 'SEMANTIC': 0.3, 'TEMPORAL': 0.05, 'CAUSAL': 0.05},
}

# App. C.2 dynamic instruction candidates, keyed by LoCoMo category id
DYNAMIC_INSTRUCTIONS = {
    1: ("Connect related facts across different nodes. For comparison queries "
        "(e.g., 'both/all'), identify commonalities between entities rather than "
        "listing individual details."),
    2: ("Resolve relative dates (e.g., 'yesterday') using the event timestamps. "
        "Output dates strictly in 'D Month YYYY' format. Calculate durations if asked."),
    3: ("Make reasonable inferences based on the user's personality traits, interests, "
        "and past behaviors. Support hypothetical ('would/could') reasoning with evidence."),
    4: ("Extract the specific entity, name, or method requested. Do not add "
        "explanations. Return the exact fact matching the query intent."),
}

CATEGORY_CONSTRAINTS = {
    1: "Multi-hop reasoning across several memories",
    2: "Temporal reasoning",
    3: "Open-domain inference",
    4: "Single-hop factual recall",
}

# QueryEngine.detect_query_type() label -> LoCoMo category id
QUERY_TYPE_TO_CATEGORY = {
    'multi_hop': 1,
    'temporal': 2,
    'open_domain': 3,
}


def predict_category(query_engine, question: str) -> int:
    """Map the engine's own query-type router to a LoCoMo category (no gold labels)."""
    return QUERY_TYPE_TO_CATEGORY.get(query_engine.detect_query_type(question), 4)


def build_paper_qa_prompt(context: str, question: str, category: Optional[int] = None) -> str:
    """Adaptive QA prompt from App. C.2."""
    category = category if category in DYNAMIC_INSTRUCTIONS else 4
    return f"""You are a precision QA assistant operating on retrieved memory contexts. Your goal is to answer the user's question accurately using only the provided information.

Context:
{context}

Current Query:
- Question: {question}
- Constraints: {CATEGORY_CONSTRAINTS[category]}

Instructions:
1. Use ONLY information explicitly stated in the context.
2. If the answer is not present, respond exactly with "Information not found".
3. Be concise (typically 1-10 words) unless detailed reasoning is required.
4. {DYNAMIC_INSTRUCTIONS[category]}

Answer:"""


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def _normalize_entity(entity: str) -> str:
    return re.sub(r'\s+', ' ', str(entity).strip().lower())


class PaperMemoryBuilder(MemoryBuilder):
    """Builds the four-graph memory as described in §3.2 / §3.4."""

    CAUSAL_SCHEMA = {
        "type": "json_schema",
        "json_schema": {
            "name": "causal_links",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "causes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "integer"},
                                "confidence": {"type": "number"}
                            },
                            "required": ["id", "confidence"],
                            "additionalProperties": False
                        }
                    }
                },
                "required": ["causes"],
                "additionalProperties": False
            }
        }
    }

    def __init__(self, *args, params: Optional[Dict] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.params = {**PAPER_PARAMS, **(params or {})}

    def build_memory(self, sample) -> Dict:
        p = self.params
        turns = []  # (session_id, session_time, turn_index, turn, prev, next)
        for session_id in sorted(sample.conversation.sessions.keys()):
            session = sample.conversation.sessions[session_id]
            session_time = self.temporal_parser.parse_session_timestamp(session.date_time)
            turns_list = list(session.turns)
            for i, turn in enumerate(turns_list):
                prev_turn = turns_list[i - 1] if i > 0 else None
                next_turn = turns_list[i + 1] if i < len(turns_list) - 1 else None
                turns.append((session_id, session_time, i, turn, prev_turn, next_turn))

        # Attribute extraction (App. C.1): one LLM call per turn, run in parallel
        def extract(item):
            session_id, session_time, _, turn, prev_turn, next_turn = item
            return self.extract_event(turn, session_id, session_time, prev_turn, next_turn)

        with ThreadPoolExecutor(max_workers=p['build_workers']) as pool:
            extracted = list(tqdm(pool.map(extract, turns), total=len(turns), desc="Extracting events"))

        # Fast path (Alg. 2): node, temporal chain, vector index — no LLM
        event_ids = []
        prev_id = None
        for (session_id, session_time, i, turn, _, _), event_data in zip(turns, extracted):
            metadata = dict(event_data['metadata'])
            metadata['session_time'] = session_time.isoformat()
            node = EventNode(
                node_type=NodeType.EVENT,
                # keep the session date; the turn index only orders events within a session
                timestamp=session_time + timedelta(seconds=i),
                content_narrative=event_data['content'],
                attributes=metadata
            )
            embedding = self.trg.encoder.encode(event_data['content'])
            if len(embedding.shape) == 2:
                embedding = embedding[0]
            node.embedding_vector = embedding.tolist()
            self.trg.graph_db.add_node(node)
            self.trg.vector_db.add_vector(vector_id=node.node_id, vector=embedding,
                                          metadata={'timestamp': node.timestamp.isoformat()})
            self.index_event(node.node_id, metadata.get('original_text', ''), metadata)
            if prev_id:
                self.trg.graph_db.add_link(Link(
                    source_node_id=prev_id, target_node_id=node.node_id,
                    link_type=LinkType.TEMPORAL, properties={'sub_type': 'PRECEDES'}))
            prev_id = node.node_id
            event_ids.append(node.node_id)

        stats = {
            'events': len(event_ids),
            'temporal': max(0, len(event_ids) - 1),
            'semantic': self._create_semantic_edges(event_ids),
            'entity': self._create_entity_graph(event_ids),
        }
        # Slow path (Alg. 3): LLM causal inference over each event's neighborhood
        stats['causal'] = self._infer_causal_edges(event_ids)
        logger.info(f"Paper-mode build complete: {stats}")
        return stats

    def _create_semantic_edges(self, event_ids: List[str]) -> int:
        p = self.params
        emb = np.array([self.trg.graph_db.get_node(n).embedding_vector for n in event_ids], dtype=np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
        sims = emb @ emb.T
        created = 0
        seen = set()
        for i in range(len(event_ids)):
            order = np.argsort(-sims[i])
            added = 0
            for j in order:
                if j == i:
                    continue
                if sims[i, j] <= p['semantic_threshold'] or added >= p['semantic_max_neighbors']:
                    break
                pair = (min(i, j), max(i, j))
                added += 1
                if pair in seen:
                    continue
                seen.add(pair)
                self.trg.graph_db.add_link(Link(
                    source_node_id=event_ids[pair[0]], target_node_id=event_ids[pair[1]],
                    link_type=LinkType.SEMANTIC,
                    properties={'sub_type': 'SIMILAR_TO', 'weight': float(sims[i, j])}))
                created += 1
        return created

    def _create_entity_graph(self, event_ids: List[str]) -> int:
        entity_nodes = {}
        created = 0
        for event_id in event_ids:
            event = self.trg.graph_db.get_node(event_id)
            for entity in event.attributes.get('entities', []):
                key = _normalize_entity(entity)
                if not key:
                    continue
                if key not in entity_nodes:
                    entity_node = EventNode(
                        node_type=NodeType.ENTITY,
                        timestamp=event.timestamp,
                        content_narrative=str(entity).strip(),
                        attributes={'entity': key}
                    )
                    self.trg.graph_db.add_node(entity_node)
                    entity_nodes[key] = entity_node.node_id
                self.trg.graph_db.add_link(Link(
                    source_node_id=event_id, target_node_id=entity_nodes[key],
                    link_type=LinkType.ENTITY, properties={'sub_type': 'REFERS_TO', 'entity': key}))
                created += 1
        return created

    def _causal_candidates(self, event_id: str) -> List[EventNode]:
        """Earlier events in the 2-hop TEMPORAL/SEMANTIC neighborhood, nearest first."""
        graph = self.trg.graph_db
        target = graph.get_node(event_id)
        frontier, seen = [event_id], {event_id}
        for _ in range(2):
            next_frontier = []
            for node_id in frontier:
                for neighbor, link in graph.get_neighbors(node_id):
                    if link.link_type not in (LinkType.TEMPORAL, LinkType.SEMANTIC):
                        continue
                    if neighbor.node_id not in seen:
                        seen.add(neighbor.node_id)
                        next_frontier.append(neighbor.node_id)
            frontier = next_frontier
        earlier = [graph.get_node(n) for n in seen
                   if n != event_id and graph.get_node(n).timestamp < target.timestamp]
        earlier.sort(key=lambda n: n.timestamp, reverse=True)
        return earlier[:self.params['causal_max_candidates']]

    def _infer_causal_edges(self, event_ids: List[str]) -> int:
        if not self.llm_controller:
            logger.warning("No LLM controller: skipping causal inference")
            return 0
        p = self.params
        graph = self.trg.graph_db

        def infer(event_id):
            target = graph.get_node(event_id)
            candidates = self._causal_candidates(event_id)
            if not candidates:
                return event_id, candidates, []
            lines = [f"{k}. [{c.attributes.get('speaker', '?')}] {c.attributes.get('original_text', c.content_narrative)}"
                     for k, c in enumerate(candidates, 1)]
            prompt = (
                "You infer causal structure in a conversation memory graph.\n\n"
                f"Target event: [{target.attributes.get('speaker', '?')}] "
                f"{target.attributes.get('original_text', target.content_narrative)}\n\n"
                "Earlier events:\n" + "\n".join(lines) + "\n\n"
                "Which earlier events causally lead to the target event (it happened, was said, "
                "or was decided because of them)? A plain reply or topic continuation is not "
                "enough; there must be a cause-effect relation. Return the ids of the causes with "
                "a confidence in [0, 1]. Return an empty list if none."
            )
            try:
                response = self.llm_controller.llm.get_completion(
                    prompt, response_format=self.CAUSAL_SCHEMA, temperature=0.0)
                causes = json.loads(response).get('causes', [])
            except Exception as e:
                logger.warning(f"Causal inference failed for {event_id}: {e}")
                causes = []
            return event_id, candidates, causes

        created = 0
        with ThreadPoolExecutor(max_workers=p['build_workers']) as pool:
            for event_id, candidates, causes in tqdm(pool.map(infer, event_ids), total=len(event_ids),
                                                     desc="Slow path: causal inference"):
                for cause in causes:
                    idx = cause.get('id')
                    confidence = float(cause.get('confidence', 0.0))
                    if not isinstance(idx, int) or not 1 <= idx <= len(candidates):
                        continue
                    if confidence <= p['causal_threshold']:
                        continue
                    graph.add_link(Link(
                        source_node_id=candidates[idx - 1].node_id, target_node_id=event_id,
                        link_type=LinkType.CAUSAL,
                        properties={'sub_type': 'LEADS_TO', 'confidence': confidence}))
                    created += 1
        return created


class PaperQueryEngine:
    """Adaptive hierarchical retrieval as described in §3.3."""

    def __init__(self, trg, node_index: dict, params: Optional[Dict] = None):
        self.trg = trg
        self.params = {**PAPER_PARAMS, **(params or {})}
        # Reuse the shipped engine for its router and keyword index search
        self.base = QueryEngine(trg, node_index)
        self.temporal_parser = TemporalParser()

        graph = trg.graph_db
        self.event_ids = [n for n, node in graph.nodes.items()
                          if node.node_type == NodeType.EVENT and node.embedding_vector]
        emb = np.array([graph.get_node(n).embedding_vector for n in self.event_ids], dtype=np.float32)
        self.event_emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
        self.event_row = {n: i for i, n in enumerate(self.event_ids)}
        self.latest_time = max((graph.get_node(n).timestamp for n in self.event_ids), default=datetime.now())

    # Stage 1 — query analysis
    def detect_query_type(self, question: str) -> str:
        return self.base.detect_query_type(question)

    def _encode_query(self, question: str) -> np.ndarray:
        q = self.trg.encoder.encode(question)
        if len(q.shape) == 2:
            q = q[0]
        return q / (np.linalg.norm(q) + 1e-8)

    def _time_ranked(self, question: str) -> List[str]:
        constraints = self.temporal_parser.extract_time_constraints(question, self.latest_time)
        start, end = constraints.get('start_date'), constraints.get('end_date')
        if not start or not end:
            return []
        start = datetime.combine(start.date(), datetime.min.time())
        end = datetime.combine(end.date(), datetime.max.time())
        center = start + (end - start) / 2
        graph = self.trg.graph_db
        hits = [n for n in self.event_ids if start <= graph.get_node(n).timestamp <= end]
        hits.sort(key=lambda n: abs((graph.get_node(n).timestamp - center).total_seconds()))
        return hits[:self.params['time_top_k']]

    # Stage 2 — anchors via RRF (Eq. 4)
    def _anchors(self, question: str, q: np.ndarray) -> List[Tuple[str, float]]:
        p = self.params
        sims = self.event_emb @ q
        vec = [self.event_ids[i] for i in np.argsort(-sims)[:p['vector_top_k']]]
        key = [n.node_id for n in self.base._keyword_search(question)
               if n.node_id in self.event_row][:p['keyword_top_k']]
        time = self._time_ranked(question)
        fused = defaultdict(float)
        for ranked in (vec, key, time):
            for rank, node_id in enumerate(ranked, 1):
                fused[node_id] += 1.0 / (p['rrf_k'] + rank)
        return sorted(fused.items(), key=lambda x: -x[1])[:p['num_anchors']]

    def _sim(self, node_id: str, q: np.ndarray) -> float:
        row = self.event_row.get(node_id)
        return float(self.event_emb[row] @ q) if row is not None else 0.0

    # Stage 3 — heuristic beam search (Eq. 5-6, Alg. 1)
    def _beam_search(self, anchors: List[str], q: np.ndarray, intent: str) -> Dict[str, float]:
        """Alg. 1. Returns each visited node's salience: the Eq. 5 score S(n_j | n_i, q) of the
        transition that admitted it (§3.3 token budgeting). The cumulative, decayed score only
        steers the beam; it grows with depth, so it is not used for ranking."""
        p = self.params
        graph = self.trg.graph_db
        w = INTENT_EDGE_WEIGHTS[intent]
        w_max = max(w.values())

        def transition(edge_type: str, node_id: str) -> float:
            return math.exp(p['lambda1'] * w.get(edge_type, 0.0) + p['lambda2'] * self._sim(node_id, q))

        # anchors enter as if reached through the intent's preferred edge
        scores = {a: math.exp(p['lambda1'] * w_max + p['lambda2'] * self._sim(a, q)) for a in anchors}
        salience = dict(scores)
        visited = set(anchors)
        frontier = list(anchors)
        for _ in range(p['max_depth']):
            candidates = {}
            for u in frontier:
                expansions = []
                for neighbor, link in graph.get_neighbors(u):
                    v = neighbor.node_id
                    if v in visited:
                        continue
                    if neighbor.node_type == NodeType.ENTITY:
                        # pass through the abstract entity node to the events that mention it
                        for event, link2 in graph.get_neighbors(v, LinkType.ENTITY):
                            if event.node_id not in visited and event.node_id != u:
                                expansions.append((event.node_id, transition('ENTITY', event.node_id)))
                    elif neighbor.node_type == NodeType.EVENT:
                        expansions.append((v, transition(link.link_type.value, v)))
                expansions.sort(key=lambda x: -x[1])
                for v, s_uv in expansions[:p['neighbors_per_node']]:
                    score_v = scores[u] * p['gamma'] + s_uv
                    if score_v > candidates.get(v, (float('-inf'), 0.0))[0]:
                        candidates[v] = (score_v, s_uv)
            if not candidates:
                break
            frontier = sorted(candidates, key=lambda v: -candidates[v][0])[:p['beam_width']]
            for v in frontier:
                scores[v], salience[v] = candidates[v]
                visited.add(v)
            if len(visited) >= p['budget']:
                break
        return salience

    # Stage 4 — narrative linearization (Eq. 7)
    def _order(self, node_ids: List[str], intent: str) -> List[str]:
        graph = self.trg.graph_db
        by_time = sorted(node_ids, key=lambda n: graph.get_node(n).timestamp)
        if intent != 'WHY':
            return by_time
        # Kahn's algorithm over causal edges inside the selection; ties broken by time
        selected = set(node_ids)
        indegree = {n: 0 for n in node_ids}
        children = defaultdict(list)
        for n in node_ids:
            for neighbor, link in graph.get_neighbors(n, LinkType.CAUSAL):
                if link.source_node_id == n and link.target_node_id in selected:
                    children[n].append(link.target_node_id)
                    indegree[link.target_node_id] += 1
        position = {n: i for i, n in enumerate(by_time)}
        ready = sorted([n for n in node_ids if indegree[n] == 0], key=position.get)
        ordered = []
        while ready:
            n = ready.pop(0)
            ordered.append(n)
            for child in children[n]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
                    ready.sort(key=position.get)
        ordered += [n for n in by_time if n not in set(ordered)]  # cycles, if any
        return ordered

    def _serialize(self, ordered: List[str], full: set) -> str:
        graph = self.trg.graph_db
        lines, skipped = [], 0
        for node_id in ordered:
            if node_id not in full:
                skipped += 1
                continue
            if skipped:
                lines.append(f"...{skipped} intermediate events...")
                skipped = 0
            node = graph.get_node(node_id)
            attrs = node.attributes
            session_time = datetime.fromisoformat(attrs['session_time']) if 'session_time' in attrs else node.timestamp
            content = f"[{attrs.get('speaker', '?')}]: {attrs.get('original_text', node.content_narrative)}"
            if attrs.get('semantic_facts'):
                content += f" (Facts: {'; '.join(attrs['semantic_facts'])})"
            stamp = session_time.strftime('%-d %B %Y' if session_time.time() == datetime.min.time() else '%-d %B %Y %H:%M')
            lines.append(f"<t:{stamp}> {content} <ref:{attrs.get('dia_id', node_id)}>")
        if skipped:
            lines.append(f"...{skipped} intermediate events...")
        return "\n".join(lines)

    def query(self, question: str, top_k: int = None) -> Tuple[QueryContext, str]:
        """top_k is accepted for interface compatibility; the budget comes from params['full_nodes']."""
        p = self.params
        intent = self.base.detect_query_intent(question)
        q = self._encode_query(question)
        anchors = [a for a, _ in self._anchors(question, q)]
        scores = self._beam_search(anchors, q, intent)

        ranked = sorted(scores, key=lambda n: -scores[n])
        full = set(ranked[:p['full_nodes']])
        ordered = self._order(ranked, intent)
        context = self._serialize(ordered, full)

        graph = self.trg.graph_db
        result = QueryContext(
            query_text=question,
            anchor_nodes=[graph.get_node(n) for n in ranked[:p['full_nodes']]],
            traversal_paths=[],
            narrative_context=f"intent={intent}, anchors={len(anchors)}, visited={len(scores)}"
        )
        result.metadata = {'intent': intent, 'anchors': len(anchors), 'visited': len(scores)}
        return result, context
