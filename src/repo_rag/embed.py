"""Embedders: convert text chunks to dense vectors.

``LocalHashEmbedder`` is the default — pure numpy, deterministic, no network.
``OpenAIEmbedder`` and ``SentenceTransformerEmbedder`` are lazy-loaded optional backends.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class Embedder(Protocol):
    """Anything that maps a list of strings to a 2-D float32 numpy array."""

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return shape ``(len(texts), dim)`` float32 array, L2-normalised."""
        ...

    @property
    def dim(self) -> int:
        """Embedding dimension."""
        ...


# ---------------------------------------------------------------------------
# LocalHashEmbedder — deterministic, numpy-only
# ---------------------------------------------------------------------------

_DEFAULT_DIM = 256
_NGRAM_SIZE = 3  # character 3-grams


class LocalHashEmbedder:
    """Deterministic char-ngram bag-of-words embedder backed by numpy only.

    Each text is tokenised into overlapping character *n*-grams; each n-gram is
    hashed (via Python's built-in ``hash()`` — deterministic within a process
    via ``PYTHONHASHSEED=0``) into one of *dim* buckets. Bucket counts are L2-
    normalised to unit vectors, making cosine similarity well-defined.

    This is **not** a semantically meaningful embedder, but it is deterministic
    and produces distinct vectors for distinct texts, which is sufficient for
    unit tests.
    """

    def __init__(self, dim: int = _DEFAULT_DIM, ngram: int = _NGRAM_SIZE) -> None:
        self._dim = dim
        self._ngram = ngram

    @property
    def dim(self) -> int:
        return self._dim

    def _text_to_vector(self, text: str) -> np.ndarray:
        text = text.lower()
        vec = np.zeros(self._dim, dtype=np.float32)
        n = self._ngram
        if len(text) < n:
            # For very short strings hash the whole string
            idx = abs(hash(text)) % self._dim
            vec[idx] += 1.0
        else:
            for i in range(len(text) - n + 1):
                gram = text[i : i + n]
                idx = abs(hash(gram)) % self._dim
                vec[idx] += 1.0
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed a list of texts; returns shape ``(len(texts), dim)``."""
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)
        rows = [self._text_to_vector(t) for t in texts]
        return np.stack(rows, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Optional backends (lazy imports)
# ---------------------------------------------------------------------------


class SentenceTransformerEmbedder:
    """Embedder backed by ``sentence-transformers``.

    Raises ``ImportError`` at instantiation time if the library is absent.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for SentenceTransformerEmbedder. "
                "Install it with: pip install sentence-transformers"
            ) from exc
        self._model = SentenceTransformer(model_name)
        self._dim: int = self._model.get_sentence_embedding_dimension()

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vecs, dtype=np.float32)


class OpenAIEmbedder:
    """Embedder backed by the OpenAI embeddings API.

    Raises ``ImportError`` if ``openai`` is not installed, or ``RuntimeError``
    if ``OPENAI_API_KEY`` is not set.
    """

    def __init__(self, model: str = "text-embedding-3-small", dim: int = 1536) -> None:
        import os

        try:
            import openai  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "openai is required for OpenAIEmbedder. Install it with: pip install openai"
            ) from exc
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY environment variable is not set.")
        self._client = openai.OpenAI(api_key=api_key)
        self._model = model
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> np.ndarray:
        response = self._client.embeddings.create(input=texts, model=self._model)
        vecs = [item.embedding for item in response.data]
        arr = np.array(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def get_embedder(
    backend: str = "local",
    **kwargs: object,
) -> Embedder:
    """Return an :class:`Embedder` by name.

    Args:
        backend: One of ``"local"``, ``"sentence-transformers"``, ``"openai"``.
        **kwargs: Passed to the embedder constructor.

    Returns:
        An :class:`Embedder` instance.
    """
    match backend:
        case "local":
            return LocalHashEmbedder(**kwargs)  # type: ignore[arg-type]
        case "sentence-transformers" | "st":
            return SentenceTransformerEmbedder(**kwargs)  # type: ignore[arg-type]
        case "openai":
            return OpenAIEmbedder(**kwargs)  # type: ignore[arg-type]
        case _:
            raise ValueError(f"Unknown embedder backend: {backend!r}")
