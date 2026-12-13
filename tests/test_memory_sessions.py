"""Hermetic tests for per-conversation session isolation, domain topics, QuizMeTool, and SaveNoteTool."""

import asyncio
import json

from app.generate import Generator
from app.index import Index
from app.memory.manager import LongTermMemory, MemoryManager, extract_domain_topics
from app.settings import Settings
from app.tools.registry import QuizMeTool, SaveNoteTool, SearchKnowledgeTool
from tests.helpers import FakeOpenAIClient, HashEmbedder


def test_per_conversation_session_isolation_and_disk_resume(tmp_path):
    mm = MemoryManager(
        long_term_path=tmp_path / "memory",
        episodic_path=tmp_path / "episodic",
    )
    c1, _ = mm.get_or_create_session("chat_one")
    c2, _ = mm.get_or_create_session("chat_two")

    mm.add_turn("Q1 about RRF", "A1 about RRF", ["search_knowledge"], conv_id=c1)
    mm.add_turn("Q2 about LoRA", "A2 about LoRA", ["search_knowledge"], conv_id=c2)

    assert len(mm.get_short_term(c1).turns) == 1
    assert mm.get_short_term(c1).turns[0].user_message == "Q1 about RRF"
    assert len(mm.get_short_term(c2).turns) == 1
    assert mm.get_short_term(c2).turns[0].user_message == "Q2 about LoRA"

    # Persist chat_one, drop from RAM, and verify resume restores history from disk
    mm.end_conversation(conv_id=c1)
    assert c1 not in mm._sessions
    assert c2 in mm._sessions  # ending c1 does not disturb c2

    resumed_id, stm = mm.get_or_create_session(c1)
    assert resumed_id == c1
    assert len(stm.turns) == 1
    assert stm.turns[0].user_message == "Q1 about RRF"


def test_episodic_list_conversations_skips_synthetic_eval_dumps(tmp_path):
    mm = MemoryManager(long_term_path=tmp_path / "m", episodic_path=tmp_path / "ep")
    mm.start_conversation("real_chat_1")
    mm.add_turn("Explain chunking", "Chunking splits docs.", ["search_knowledge"], conv_id="real_chat_1")
    mm.end_conversation(conv_id="real_chat_1")

    # Write a synthetic eval dump directly to verify filtering
    mm.start_conversation("eval_conv1")
    mm.add_turn("Fake", "Fake", [], conv_id="eval_conv1")
    mm.end_conversation(conv_id="eval_conv1")

    listed = mm.episodic.list_conversations()
    ids = [c["conversation_id"] for c in listed]
    assert "real_chat_1" in ids
    assert "eval_conv1" not in ids


def test_domain_topic_extraction_and_weakness_scoring(tmp_path):
    assert "hybrid-retrieval" in extract_domain_topics("How does BM25 + RRF work?")
    assert "fine-tuning" in extract_domain_topics("Explain LoRA rank selection")

    ltm = LongTermMemory(tmp_path / "memory")
    mm = MemoryManager(long_term_path=tmp_path / "memory", episodic_path=tmp_path / "ep")
    mm.start_conversation("study1")
    mm.add_turn(
        "I am confused about LoRA adapters and PEFT, can you explain again?",
        "LoRA trains low-rank matrices.",
        ["search_knowledge"],
        success=True,
        conv_id="study1",
    )
    assert "fine-tuning" in mm.long_term.topics
    assert "search_knowledge" not in mm.long_term.topics
    assert mm.long_term.topics["fine-tuning"].weakness_score > 0
    assert mm.get_weakest_topic() == "fine-tuning"

    ranked = mm.long_term.get_ranked_topics()
    assert ranked[0]["topic"] == "fine-tuning"
    # Verify reload from disk works
    ltm2 = LongTermMemory(tmp_path / "memory")
    assert "fine-tuning" in ltm2.topics
    assert ltm is not ltm2


def test_quiz_me_tool_grounded_fallback_and_llm(tmp_path):
    settings = Settings(llm_api_key="", use_rerank=False)
    settings.chunk_strategy = "recursive"
    idx = Index(settings, HashEmbedder(dim=32))
    idx.add_documents(
        {
            "hybrid-retrieval.md": "# RRF Formula\nReciprocal Rank Fusion combines BM25 and dense ranks with k=60."
        }
    )
    mm = MemoryManager(long_term_path=tmp_path / "m", episodic_path=tmp_path / "ep")
    mm.start_conversation("q1")
    mm.add_turn("I am confused about RRF", "RRF merges ranks.", ["search_knowledge"], conv_id="q1")

    # 1. Hermetic fallback without LLM
    quiz_tool = QuizMeTool(mm, index=idx, generator=None)
    res = asyncio.run(quiz_tool.execute())
    assert res.success is True
    assert res.data["topic"] == "hybrid-retrieval"
    assert res.data["sources"]
    assert "hybrid-retrieval.md" in res.data["expected_answer"]

    # 2. Grounded LLM path with FakeOpenAIClient
    fake_llm = Generator(
        settings,
        client=FakeOpenAIClient(
            script=[
                json.dumps(
                    {
                        "question": "What default k value does RRF use?",
                        "expected_answer": "k=60.",
                        "hint": "Look at the RRF formula.",
                    }
                )
            ]
        ),
    )
    quiz_tool_llm = QuizMeTool(mm, index=idx, generator=fake_llm)
    res2 = asyncio.run(quiz_tool_llm.execute(topic="hybrid-retrieval"))
    assert res2.success is True
    assert res2.data["question"] == "What default k value does RRF use?"
    assert res2.data["expected_answer"] == "k=60."


def test_save_note_tool_live_indexes_into_search(tmp_path):
    settings = Settings(llm_api_key="", use_rerank=False)
    settings.chunk_strategy = "recursive"
    idx = Index(settings, HashEmbedder(dim=32))
    idx.add_documents({"base.md": "Baseline AI engineering doc."})

    note_tool = SaveNoteTool(notes_dir=tmp_path / "notes", index=idx)
    res = asyncio.run(
        note_tool.execute(
            title="Zephyr Note",
            content="ZephyrQuantization reduces KV cache footprint by 4x.",
            tags=["serving"],
        )
    )
    assert res.success is True
    assert res.data["indexed_chunks"] >= 1

    search_tool = SearchKnowledgeTool(idx, use_rerank=False)
    found = asyncio.run(search_tool.execute(query="ZephyrQuantization KV cache", top_k=2))
    assert found.success is True
    assert any("ZephyrQuantization" in item["text"] for item in found.data)
