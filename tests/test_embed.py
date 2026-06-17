"""Tests for repo_rag.embed: LocalHashEmbedder and the Embedder protocol."""

from __future__ import annotations

import numpy as np
import pytest

from repo_rag.embed import Embedder, LocalHashEmbedder, get_embedder


class TestLocalHashEmbedder:
    def test_returns_correct_shape(self) -> None:
        emb = LocalHashEmbedder(dim=64)
        texts = ["hello world", "foo bar baz"]
        out = emb.embed(texts)
        assert out.shape == (2, 64)

    def test_dtype_is_float32(self) -> None:
        emb = LocalHashEmbedder(dim=64)
        out = emb.embed(["test"])
        assert out.dtype == np.float32

    def test_vectors_are_unit_normalised(self) -> None:
        emb = LocalHashEmbedder(dim=128)
        texts = ["authentication password hash", "debounce function javascript"]
        out = emb.embed(texts)
        norms = np.linalg.norm(out, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    def test_deterministic_across_calls(self) -> None:
        emb = LocalHashEmbedder(dim=128)
        text = ["same text repeated"]
        v1 = emb.embed(text)
        v2 = emb.embed(text)
        np.testing.assert_array_equal(v1, v2)

    def test_different_texts_give_different_vectors(self) -> None:
        emb = LocalHashEmbedder(dim=256)
        out = emb.embed(["authentication", "javascript debounce"])
        # Cosine similarity should not be 1.0
        sim = float(out[0] @ out[1])
        assert sim < 0.999, "Different texts should produce distinct vectors"

    def test_empty_input_returns_empty_array(self) -> None:
        emb = LocalHashEmbedder(dim=64)
        out = emb.embed([])
        assert out.shape == (0, 64)

    def test_single_char_text(self) -> None:
        emb = LocalHashEmbedder(dim=64)
        out = emb.embed(["x"])
        assert out.shape == (1, 64)

    def test_dim_property(self) -> None:
        emb = LocalHashEmbedder(dim=42)
        assert emb.dim == 42

    def test_satisfies_embedder_protocol(self) -> None:
        emb = LocalHashEmbedder()
        assert isinstance(emb, Embedder)


class TestGetEmbedder:
    def test_local_backend(self) -> None:
        emb = get_embedder("local")
        assert isinstance(emb, LocalHashEmbedder)

    def test_unknown_backend_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown embedder backend"):
            get_embedder("nonexistent-backend")

    def test_optional_backends_raise_import_error(self) -> None:
        """sentence-transformers and openai are not installed; must raise ImportError."""
        with pytest.raises(ImportError):
            get_embedder("sentence-transformers")

    def test_openai_backend_raises_import_error(self) -> None:
        with pytest.raises((ImportError, RuntimeError)):
            get_embedder("openai")
