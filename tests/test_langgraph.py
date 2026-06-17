"""Verify the real LangGraph StateGraph path when langgraph is installed.

Skipped automatically when langgraph is absent (e.g. the light CI install), so the
core suite never depends on it — but when langgraph IS present, this proves the
agentic graph actually compiles and runs, not just that the import exists.
"""

from __future__ import annotations

import pytest

from repo_rag.agent import LangGraphAgent, StubLLM
from repo_rag.embed import LocalHashEmbedder
from repo_rag.ingest import ingest_repo
from repo_rag.store import VectorStore

pytest.importorskip("langgraph")


def test_langgraph_agent_runs(sample_repo_path):
    embedder = LocalHashEmbedder()
    chunks = ingest_repo(sample_repo_path)
    store = VectorStore()
    store.add(chunks, embedder.embed([c.text for c in chunks]))
    agent = LangGraphAgent(store=store, embedder=embedder, llm=StubLLM())

    result = agent.run("How does authentication work?")

    assert result.answer  # non-empty answer from the compiled graph
    assert result.citations  # real file paths surfaced by the retrieve node
    assert all(isinstance(c, str) for c in result.citations)
    # every citation is a real source file from the retrieved chunks
    sources = {r.chunk.source for r in result.retrieved}
    assert set(result.citations) <= sources
