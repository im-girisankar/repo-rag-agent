"""Tests for repo_rag.agent: StubLLM + SimpleRAGAgent graph."""

from __future__ import annotations

from pathlib import Path

from repo_rag.agent import AgentResult, SimpleRAGAgent, StubLLM, build_agent
from repo_rag.embed import LocalHashEmbedder
from repo_rag.ingest import ingest_repo
from repo_rag.store import VectorStore


def _build_store_and_embedder(repo_path: Path) -> tuple[VectorStore, LocalHashEmbedder]:
    """Helper: ingest repo, embed chunks, return populated store + embedder."""
    chunks = ingest_repo(repo_path)
    emb = LocalHashEmbedder(dim=256)
    store = VectorStore()
    store.add(chunks, emb.embed([c.text for c in chunks]))
    return store, emb


class TestStubLLM:
    def test_complete_returns_string(self) -> None:
        llm = StubLLM()
        result = llm.complete("What does auth.py do?", "### auth.py\nsome context")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_complete_mentions_source(self) -> None:
        llm = StubLLM()
        context = "### auth.py (lines 1-10)\ndef hash_password():\n    pass"
        answer = llm.complete("How is password hashed?", context)
        assert "auth.py" in answer

    def test_complete_with_empty_context(self) -> None:
        llm = StubLLM()
        answer = llm.complete("something", "")
        assert isinstance(answer, str)
        assert "no context" in answer.lower() or len(answer) > 0


class TestSimpleRAGAgent:
    def test_run_returns_agent_result(self, sample_repo_path: Path) -> None:
        store, emb = _build_store_and_embedder(sample_repo_path)
        agent = SimpleRAGAgent(store=store, embedder=emb, llm=StubLLM())
        result = agent.run("How is password hashed?")
        assert isinstance(result, AgentResult)

    def test_answer_is_nonempty_string(self, sample_repo_path: Path) -> None:
        store, emb = _build_store_and_embedder(sample_repo_path)
        agent = SimpleRAGAgent(store=store, embedder=emb, llm=StubLLM())
        result = agent.run("How is the password hashed?")
        assert isinstance(result.answer, str)
        assert len(result.answer) > 0

    def test_citations_are_real_file_paths(self, sample_repo_path: Path) -> None:
        """Citations must be file paths that actually exist in the fixture repo."""
        store, emb = _build_store_and_embedder(sample_repo_path)
        agent = SimpleRAGAgent(store=store, embedder=emb, llm=StubLLM())
        result = agent.run("How is the password hashed?")
        assert isinstance(result.citations, list)
        assert len(result.citations) > 0
        for citation in result.citations:
            assert isinstance(citation, str)
            # Citation is a relative path; it should name a real fixture file
            assert any(
                citation.endswith(name)
                for name in ["auth.py", "config.py", "utils.js", "README.md"]
            ), f"Unexpected citation path: {citation}"

    def test_auth_query_cites_auth_py(self, sample_repo_path: Path) -> None:
        """A question about password hashing should cite auth.py."""
        store, emb = _build_store_and_embedder(sample_repo_path)
        agent = SimpleRAGAgent(store=store, embedder=emb, llm=StubLLM(), top_k=5)
        result = agent.run("How does password hashing work?")
        assert any("auth.py" in c for c in result.citations), (
            f"Expected auth.py in citations, got: {result.citations}"
        )

    def test_citations_are_deduplicated(self, sample_repo_path: Path) -> None:
        store, emb = _build_store_and_embedder(sample_repo_path)
        agent = SimpleRAGAgent(store=store, embedder=emb, llm=StubLLM(), top_k=10)
        result = agent.run("password hash token")
        assert len(result.citations) == len(set(result.citations))

    def test_retrieved_chunks_have_sources(self, sample_repo_path: Path) -> None:
        store, emb = _build_store_and_embedder(sample_repo_path)
        agent = SimpleRAGAgent(store=store, embedder=emb, llm=StubLLM())
        result = agent.run("What environment variables are needed?")
        for sr in result.retrieved:
            assert isinstance(sr.chunk.source, str)
            assert sr.chunk.source  # not empty


class TestBuildAgent:
    def test_returns_simple_rag_agent_by_default(self, sample_repo_path: Path) -> None:
        store, emb = _build_store_and_embedder(sample_repo_path)
        agent = build_agent(store=store, embedder=emb, llm=StubLLM())
        assert isinstance(agent, SimpleRAGAgent)

    def test_uses_stub_llm_when_no_api_key(self, sample_repo_path: Path, monkeypatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        store, emb = _build_store_and_embedder(sample_repo_path)
        agent = build_agent(store=store, embedder=emb)
        # Should not raise; StubLLM is used
        result = agent.run("test question")
        assert isinstance(result.answer, str)

    def test_langgraph_falls_back_gracefully(self, sample_repo_path: Path) -> None:
        """use_langgraph=True must not raise when langgraph isn't installed."""
        store, emb = _build_store_and_embedder(sample_repo_path)
        # Should silently fall back to SimpleRAGAgent
        agent = build_agent(store=store, embedder=emb, llm=StubLLM(), use_langgraph=True)
        result = agent.run("test")
        assert isinstance(result.answer, str)
