"""
Loader for MedMemoryBench (github.com/AQ-MedAI/MedMemoryBench), English split.

Converts one persona into the LoCoMoSample structure that MAGMA's builders expect:
- each dialogue session becomes a `Session` whose `date_time` is the session's event date in
  LoCoMo format ("12:00 pm on 5 January, 2024"), so the shipped TemporalParser parses it;
- each message becomes a `Turn` with speaker "Patient" (user) or "Doctor" (assistant) and
  dia_id "D<session>:<message index>".

Queries are returned separately as `MedQuery` objects. The answering side may only read
`query_id`, `question` and `session_id` (the checkpoint: memory holds sessions <= session_id).
`query_type`, `answers` and the other gold fields are kept in `gold` for scoring only.

Protocol (benchmarks/medmemorybench/dataset.py in MedMemoryBench): sessions are injected in
order, and after every 10 regular sessions the queries attached to that session are asked.
"""

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from utils.load_dataset import Conversation, LoCoMoSample, Session, Turn, EventSummary, Observation

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "MedMemoryBench" / "data" / "MedMemoryBench_EN"

ROLE_TO_SPEAKER = {"user": "Patient", "assistant": "Doctor"}


@dataclass
class MedQuery:
    query_id: str
    question: str
    session_id: int                      # checkpoint session (answer with sessions <= this)
    gold: Dict = field(default_factory=dict)   # query_type, answers, metadata, ... (scoring only)


def _locomo_date(date_str: Optional[str]) -> Optional[str]:
    """'2024-01-05' -> '12:00 pm on 5 January, 2024' (the format TemporalParser understands)."""
    if not date_str:
        return None
    for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S"):
        try:
            d = datetime.strptime(str(date_str).strip(), fmt)
            return f"12:00 pm on {d.day} {d.strftime('%B')}, {d.year}"
        except ValueError:
            continue
    return None


def load_persona(persona_id: int, root: Union[str, Path] = DEFAULT_ROOT,
                 max_session: Optional[int] = None) -> Tuple[LoCoMoSample, List[MedQuery]]:
    """Load one persona (clean dialogues, the benchmark default `inject_noise: false`).
    `max_session` keeps only sessions with session_id <= max_session."""
    eval_dir = Path(root) / f"persona_{persona_id}" / "eval"
    dialogues_file = eval_dir / "generated_dialogues.json"
    with open(dialogues_file, encoding="utf-8") as f:
        sessions_data = json.load(f)["sessions"]

    sessions: Dict[int, Session] = {}
    last_date = None
    for idx, s in enumerate(sessions_data, 1):
        session_id = int(s.get("session_id", idx))
        if max_session is not None and session_id > max_session:
            continue
        date_time = _locomo_date((s.get("event_info") or {}).get("date")) or last_date
        last_date = date_time
        turns = []
        for k, msg in enumerate(s.get("messages", []), 1):
            text = (msg.get("content") or "").strip()
            if not text:
                continue
            turns.append(Turn(speaker=ROLE_TO_SPEAKER.get(msg.get("role"), msg.get("role", "unknown")),
                              dia_id=f"D{session_id}:{k}", text=text))
        if turns and date_time:
            sessions[session_id] = Session(session_id=session_id, date_time=date_time, turns=turns)

    with open(eval_dir / "generated_queries.json", encoding="utf-8") as f:
        queries_data = json.load(f)["queries"]
    queries = [MedQuery(query_id=q["query_id"], question=q["question"], session_id=int(q["session_id"]),
                        gold={k: v for k, v in q.items() if k not in ("query_id", "question", "session_id")})
               for q in queries_data]

    sample = LoCoMoSample(
        sample_id=f"medmem_persona_{persona_id}",
        qa=[],  # questions are handled by the MedMemoryBench driver, not TestHarness
        conversation=Conversation(speaker_a="Patient", speaker_b="Doctor", sessions=sessions),
        event_summary=EventSummary(events={}),
        observation=Observation(observations={}),
        session_summary={},  # MedMemoryBench has no session summaries -> no SESSION nodes
    )
    return sample, queries
