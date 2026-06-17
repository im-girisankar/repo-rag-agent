"""Tests for repo_rag.store: VectorStore cosine retrieval."""

from __future__ import annotations

import numpy as np
import pytest

from repo_rag.embed import LocalHashEmbedder
from repo_rag.ingest import Chunk, ingest_repo
from repo_rag.store import SearchResult, VectorStore


def _make_chunk(text: str, source: str = "file.py", start: int = 1) -> Chunk:
    lines = text.count("\n") + 1
    return Chunk(text=text, source=source, start_line=start, end_line=start + lines - 1)


class TestVectorStore:
    def test_add_and_len(self) -> None:
        store = VectorStore()
        assert len(store) == 0
        chunks = [_make_chunk("hello world"), _make_chunk("foo bar")]
        emb = LocalHashEmbedder(dim=64)
        vecs = emb.embed([c.text for c in chunks])
        store.add(chunks, vecs)
        assert len(store) == 2

    def test_search_returns_results(self) -> None:
        store = VectorStore()
        chunks = [_make_chunk("password hash"), _make_chunk("debounce timer")]
        emb = LocalHashEmbedder(dim=128)
        store.add(chunks, emb.embed([c.text for c in chunks]))
        results = store.search(emb.embed(["password"])[0], top_k=2)
        assert len(results) > 0
        assert all(isinstance(r, SearchResult) for r in results)

    def test_search_respects_top_k(self) -> None:
        store = VectorStore()
        chunks = [_make_chunk(f"document {i}") for i in range(10)]
        emb = LocalHashEmbedder(dim=64)
        store.add(chunks, emb.embed([c.text for c in chunks]))
        results = store.search(emb.embed(["document"])[0], top_k=3)
        assert len(results) <= 3

    def test_results_sorted_by_score_descending(self) -> None:
        store = VectorStore()
        chunks = [_make_chunk(f"doc {i}") for i in range(5)]
        emb = LocalHashEmbedder(dim=64)
        store.add(chunks, emb.embed([c.text for c in chunks]))
        results = store.search(emb.embed(["doc"])[0], top_k=5)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_scores_are_in_valid_range(self) -> None:
        store = VectorStore()
        chunks = [_make_chunk("alpha"), _make_chunk("beta")]
        emb = LocalHashEmbedder(dim=64)
        store.add(chunks, emb.embed([c.text for c in chunks]))
        results = store.search(emb.embed(["alpha"])[0], top_k=2)
        for r in results:
            assert -1.01 <= r.score <= 1.01

    def test_search_empty_store_returns_empty(self) -> None:
        store = VectorStore()
        emb = LocalHashEmbedder(dim=64)
        results = store.search(emb.embed(["test"])[0])
        assert results == []

    def test_add_raises_on_shape_mismatch(self) -> None:
        store = VectorStore()
        chunks = [_make_chunk("a"), _make_chunk("b")]
        bad_vecs = np.random.rand(3, 64).astype(np.float32)  # 3 vecs for 2 chunks
        with pytest.raises(ValueError, match="chunks length"):
            store.add(chunks, bad_vecs)

    def test_add_empty_is_noop(self) -> None:
        store = VectorStore()
        store.add([], np.empty((0, 64), dtype=np.float32))
        assert len(store) == 0


class TestRetrievalCorrectness:
    """End-to-end: the correct file is retrieved for an obvious query."""

    def test_auth_chunk_retrieved_for_password_query(self, sample_repo_path) -> None:
        """Querying 'password hashing' must return a chunk from auth.py."""

        chunks = ingest_repo(sample_repo_path)
        emb = LocalHashEmbedder(dim=256)
        store = VectorStore()
        texts = [c.text for c in chunks]
        store.add(chunks, emb.embed(texts))

        query = "password hashing salt SHA-256"
        q_vec = emb.embed([query])[0]
        results = store.search(q_vec, top_k=5)

        assert results, "Should retrieve at least one result"
        top_sources = [r.chunk.source for r in results]
        # auth.py contains password/hash/salt — must appear in top-5
        assert any("auth.py" in src for src in top_sources), (
            f"Expected auth.py in top-5 results, got: {top_sources}"
        )

    def test_js_chunk_retrieved_for_debounce_query(self, sample_repo_path) -> None:
        """Querying 'debounce javascript' must return a chunk from utils.js."""
        chunks = ingest_repo(sample_repo_path)
        emb = LocalHashEmbedder(dim=256)
        store = VectorStore()
        store.add(chunks, emb.embed([c.text for c in chunks]))

        q_vec = emb.embed(["debounce javascript timer"])[0]
        results = store.search(q_vec, top_k=5)
        top_sources = [r.chunk.source for r in results]
        assert any("utils.js" in src for src in top_sources), (
            f"Expected utils.js in top-5 results, got: {top_sources}"
        )

    def test_config_chunk_retrieved_for_env_var_query(self, sample_repo_path) -> None:
        """Querying 'environment variables configuration' must hit config.py."""
        chunks = ingest_repo(sample_repo_path)
        emb = LocalHashEmbedder(dim=256)
        store = VectorStore()
        store.add(chunks, emb.embed([c.text for c in chunks]))

        q_vec = emb.embed(["environment variables configuration SECRET_KEY"])[0]
        results = store.search(q_vec, top_k=5)
        top_sources = [r.chunk.source for r in results]
        assert any("config.py" in src for src in top_sources), (
            f"Expected config.py in top-5 results, got: {top_sources}"
        )
