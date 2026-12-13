from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from app.tracing import validate_safe_id


@dataclass
class ConversationTurn:
    """One user-assistant exchange."""

    turn_id: str
    timestamp: float
    user_message: str
    assistant_message: str
    tools_used: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)
    success: bool = True
    trace_id: str = ""


@dataclass
class TopicSummary:
    """Aggregated knowledge about a topic."""

    topic: str
    summary: str
    turn_count: int = 0
    last_updated: float = field(default_factory=time.time)
    weakness_score: float = 0.0  # 0=strong, 1=weak


class ShortTermMemory:
    """Sliding window of recent conversation turns."""

    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self.turns: list[ConversationTurn] = []

    def add(self, turn: ConversationTurn) -> None:
        self.turns.append(turn)
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns :]

    def get_context(self, include_tools: bool = True) -> str:
        """Format recent turns for LLM context."""
        lines = []
        for t in self.turns:
            lines.append(f"User: {t.user_message}")
            lines.append(f"Assistant: {t.assistant_message}")
            if include_tools and t.tools_used:
                lines.append(f"[Tools: {', '.join(t.tools_used)}]")
        return "\n".join(lines)

    def get_messages(self) -> list[dict]:
        """OpenAI-compatible message list."""
        msgs = []
        for t in self.turns:
            msgs.append({"role": "user", "content": t.user_message})
            msgs.append({"role": "assistant", "content": t.assistant_message})
        return msgs


_TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "hybrid-retrieval": (
        "hybrid retrieval",
        "bm25",
        "rrf",
        "reciprocal rank fusion",
        "dense search",
        "sparse",
        "retrieval",
        "vector search",
        "rerank",
        "cross-encoder",
        "rag",
    ),
    "chunking": (
        "chunk",
        "chunking",
        "chunk size",
        "overlap",
        "recursive splitter",
        "semantic chunk",
        "markdown split",
    ),
    "evaluation": (
        "eval",
        "mrr",
        "hit rate",
        "hit@",
        "faithfulness",
        "relevance",
        "llm-as-judge",
        "golden dataset",
        "drift",
        "benchmark",
    ),
    "agents": (
        "agent",
        "react",
        "tool calling",
        "function calling",
        "agent loop",
        "planning",
        "cycle detection",
        "guardrail",
    ),
    "fine-tuning": (
        "fine-tun",
        "finetun",
        "lora",
        "qlora",
        "sft",
        "dpo",
        "peft",
        "adapter",
        "trl",
    ),
    "llm-serving": (
        "vllm",
        "serving",
        "kv cache",
        "pagedattention",
        "quantization",
        "throughput",
        "latency",
        "batching",
        "ttft",
    ),
    "prompt-engineering": (
        "prompt",
        "few-shot",
        "chain of thought",
        "cot",
        "system prompt",
        "structured output",
        "json mode",
    ),
}

_CONFUSION_CUES = (
    "don't understand",
    "dont understand",
    "do not understand",
    "confused",
    "still unclear",
    "not clear",
    "explain again",
    "simpler",
    "struggling",
    "lost me",
    "why does that",
)


def extract_domain_topics(text: str, explicit_topics: list[str] | None = None) -> list[str]:
    """Extract canonical AI-engineering topics from explicit tags and message text."""
    found: list[str] = []
    for raw in explicit_topics or []:
        t = raw.strip().lower()
        if t and t not in found and not t.startswith("notes/"):
            found.append(t)
    low = (text or "").lower()
    for topic, keywords in _TOPIC_KEYWORDS.items():
        if topic not in found and any(kw in low for kw in keywords):
            found.append(topic)
    return found


class LongTermMemory:
    """Persistent topic summaries + weak-area tracking."""

    def __init__(self, storage_path: Path | str = "data/memory"):
        self.path = Path(storage_path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.topics: dict[str, TopicSummary] = {}
        self._load()

    def _load(self) -> None:
        file = self.path / "topics.json"
        if file.exists():
            data = json.loads(file.read_text(encoding="utf-8"))
            self.topics = {k: TopicSummary(**v) for k, v in data.items()}

    def _save(self) -> None:
        file = self.path / "topics.json"
        data = {k: v.__dict__ for k, v in self.topics.items()}
        file.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def update_from_turn(self, turn: ConversationTurn) -> None:
        """Extract domain topics from turn and update mastery/weakness scores."""
        domain_topics = extract_domain_topics(
            f"{turn.user_message}\n{turn.assistant_message}",
            explicit_topics=turn.topics,
        )
        # Fallback to tool names only when no domain topic could be extracted
        topics = domain_topics if domain_topics else list(dict.fromkeys(turn.tools_used))
        if domain_topics and not turn.topics:
            turn.topics = list(domain_topics)

        low_user = (turn.user_message or "").lower()
        confused = any(cue in low_user for cue in _CONFUSION_CUES)

        for topic in topics:
            if topic not in self.topics:
                self.topics[topic] = TopicSummary(topic=topic, summary="")
            ts = self.topics[topic]
            ts.turn_count += 1
            ts.last_updated = time.time()
            if not turn.success:
                ts.weakness_score = round(min(1.0, ts.weakness_score + 0.15), 3)
            elif confused:
                ts.weakness_score = round(min(1.0, ts.weakness_score + 0.10), 3)
            else:
                ts.weakness_score = round(max(0.0, ts.weakness_score - 0.05), 3)
        self._save()

    def get_weakest_topic(self) -> str | None:
        if not self.topics:
            return None
        return max(self.topics.values(), key=lambda t: (t.weakness_score, t.turn_count)).topic

    def get_ranked_topics(self, limit: int = 8) -> list[dict]:
        """Return topics sorted by weakness (highest first), then activity."""
        ordered = sorted(
            self.topics.values(),
            key=lambda t: (t.weakness_score, t.turn_count),
            reverse=True,
        )[:limit]
        return [
            {
                "topic": t.topic,
                "turn_count": t.turn_count,
                "weakness_score": round(t.weakness_score, 3),
                "summary": t.summary,
            }
            for t in ordered
        ]

    def get_topic_summary(self, topic: str) -> str | None:
        ts = self.topics.get(topic)
        return ts.summary if ts else None

    def set_topic_summary(self, topic: str, summary: str) -> None:
        if topic not in self.topics:
            self.topics[topic] = TopicSummary(topic=topic, summary=summary)
        else:
            self.topics[topic].summary = summary
        self._save()


class EpisodicMemory:
    """Full conversation traces for debugging/training (Phase 3)."""

    def __init__(self, storage_path: Path | str = "data/episodic"):
        self.path = Path(storage_path)
        self.path.mkdir(parents=True, exist_ok=True)

    def _safe_path(self, conv_id: str) -> Path:
        safe_id = validate_safe_id(conv_id, "conversation_id")
        base = self.path.resolve()
        file = (base / f"{safe_id}.json").resolve()
        if file.parent != base:
            raise ValueError("Invalid conversation_id path")
        return file

    def save_conversation(
        self, conv_id: str, turns: list[ConversationTurn], metadata: dict | None = None
    ) -> None:
        file = self._safe_path(conv_id)
        data = {
            "conversation_id": conv_id,
            "created_at": datetime.now().isoformat(),
            "metadata": metadata or {},
            "turns": [t.__dict__ for t in turns],
        }
        file.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load_conversation(self, conv_id: str) -> dict | None:
        file = self._safe_path(conv_id)
        if not file.exists():
            return None
        return json.loads(file.read_text(encoding="utf-8"))

    def list_conversations(self, limit: int = 30) -> list[dict]:
        """Return recent saved conversations (metadata + first prompt preview)."""
        if not self.path.exists():
            return []
        files = sorted(
            self.path.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        items: list[dict] = []
        for path in files:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            conv_id = str(data.get("conversation_id") or path.stem)
            if conv_id.startswith("eval_") or (data.get("metadata") or {}).get("test_id"):
                continue
            turns = data.get("turns") or []
            first_q = str(turns[0].get("user_message", ""))[:80] if turns else ""
            items.append(
                {
                    "conversation_id": conv_id,
                    "created_at": data.get("created_at", ""),
                    "turn_count": len(turns),
                    "preview": first_q,
                }
            )
            if len(items) >= limit:
                break
        return items


@dataclass
class _ConversationSession:
    """Isolated short-term state for a single conversation_id."""

    conv_id: str
    short_term: ShortTermMemory
    turns: list[ConversationTurn] = field(default_factory=list)


class MemoryManager:
    """Unified memory interface for the agent with per-conversation isolation."""

    def __init__(
        self,
        short_term_max: int = 10,
        long_term_path: Path | str = "data/memory",
        episodic_path: Path | str = "data/episodic",
    ):
        self.short_term_max = short_term_max
        self.long_term = LongTermMemory(long_term_path)
        self.episodic = EpisodicMemory(episodic_path)
        self._sessions: dict[str, _ConversationSession] = {}
        self._default_short_term = ShortTermMemory(max_turns=short_term_max)
        self.current_conv_id: str | None = None

    @property
    def short_term(self) -> ShortTermMemory:
        """Short-term window for the active conversation (backwards-compatible)."""
        if self.current_conv_id and self.current_conv_id in self._sessions:
            return self._sessions[self.current_conv_id].short_term
        return self._default_short_term

    @property
    def current_turns(self) -> list[ConversationTurn]:
        if self.current_conv_id and self.current_conv_id in self._sessions:
            return self._sessions[self.current_conv_id].turns
        return []

    def _hydrate_session(self, conv_id: str) -> _ConversationSession:
        safe_id = validate_safe_id(conv_id, "conversation_id")
        existing = self._sessions.get(safe_id)
        if existing is not None:
            return existing
        stm = ShortTermMemory(max_turns=self.short_term_max)
        turns: list[ConversationTurn] = []
        saved = self.episodic.load_conversation(safe_id)
        if saved and isinstance(saved.get("turns"), list):
            for raw in saved["turns"]:
                if isinstance(raw, dict) and "user_message" in raw:
                    turn = ConversationTurn(
                        turn_id=str(raw.get("turn_id") or uuid.uuid4().hex[:8]),
                        timestamp=float(raw.get("timestamp") or 0.0),
                        user_message=str(raw.get("user_message") or ""),
                        assistant_message=str(raw.get("assistant_message") or ""),
                        tools_used=list(raw.get("tools_used") or []),
                        topics=list(raw.get("topics") or []),
                        success=bool(raw.get("success", True)),
                        trace_id=str(raw.get("trace_id") or ""),
                    )
                    stm.add(turn)
                    turns.append(turn)
        session = _ConversationSession(conv_id=safe_id, short_term=stm, turns=turns)
        self._sessions[safe_id] = session
        return session

    def get_or_create_session(self, conv_id: str | None = None) -> tuple[str, ShortTermMemory]:
        """Return (conv_id, ShortTermMemory) isolated to conv_id, restoring from disk if saved."""
        if conv_id is None:
            cid = uuid.uuid4().hex[:12]
            session = _ConversationSession(
                conv_id=cid,
                short_term=ShortTermMemory(max_turns=self.short_term_max),
            )
            self._sessions[cid] = session
            self.current_conv_id = cid
            return cid, session.short_term
        session = self._hydrate_session(conv_id)
        self.current_conv_id = session.conv_id
        return session.conv_id, session.short_term

    def get_short_term(self, conv_id: str | None = None) -> ShortTermMemory:
        """Return short-term memory scoped to conv_id (or active session)."""
        target = conv_id or self.current_conv_id
        if target:
            return self._hydrate_session(target).short_term
        return self._default_short_term

    def start_conversation(self, conv_id: str | None = None) -> str:
        cid = validate_safe_id(conv_id, "conversation_id") if conv_id else uuid.uuid4().hex[:12]
        self._sessions[cid] = _ConversationSession(
            conv_id=cid,
            short_term=ShortTermMemory(max_turns=self.short_term_max),
        )
        self.current_conv_id = cid
        return cid

    def add_turn(
        self,
        user_msg: str,
        assistant_msg: str,
        tools_used: list[str],
        success: bool = True,
        trace_id: str = "",
        topics: list[str] | None = None,
        conv_id: str | None = None,
    ) -> ConversationTurn:
        turn = ConversationTurn(
            turn_id=uuid.uuid4().hex[:8],
            timestamp=time.time(),
            user_message=user_msg,
            assistant_message=assistant_msg,
            tools_used=tools_used,
            topics=list(topics or []),
            success=success,
            trace_id=trace_id,
        )
        target = conv_id or self.current_conv_id
        if target:
            session = self._hydrate_session(target)
            session.short_term.add(turn)
            session.turns.append(turn)
        else:
            self._default_short_term.add(turn)
        self.long_term.update_from_turn(turn)
        return turn

    def end_conversation(
        self,
        metadata: dict | None = None,
        *,
        persist: bool = True,
        conv_id: str | None = None,
    ) -> None:
        # persist=False: eval/e2e runs are synthetic (fake LLM) and must never
        # land in data/episodic — that directory is training data (P3.1 input).
        target = conv_id or self.current_conv_id
        if target:
            session = self._sessions.pop(target, None)
            if persist and session and session.turns:
                self.episodic.save_conversation(target, session.turns, metadata)
        if target is None or target == self.current_conv_id:
            self.current_conv_id = None

    def get_weakest_topic(self) -> str | None:
        return self.long_term.get_weakest_topic()
