"""Vector store: add chunks, search by cosine similarity.

The default ``VectorStore`` uses pure numpy.  An optional ``ChromaStore`` backend
is lazy-loaded when ``chromadb`` is installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from repo_rag.ingest import Chunk

# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SearchResult:
    """A retrieved chunk with its cosine-similarity score."""

    chunk: Chunk
    score: float


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class Store(Protocol):
    """Common interface for vector stores."""

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        """Index *chunks* using pre-computed *embeddings* (shape ``(N, dim)``)."""
        ...

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        """Return up to *top_k* chunks closest to *query_vec* by cosine similarity."""
        ...

    def __len__(self) -> int:
        """Return the number of indexed chunks."""
        ...


# ---------------------------------------------------------------------------
# Numpy-backed vector store
# ---------------------------------------------------------------------------


class VectorStore:
    """In-memory vector store backed by numpy cosine similarity.

    All vectors are assumed to be L2-normalised; cosine similarity is therefore
    equivalent to a dot product.
    """

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._matrix: np.ndarray = np.empty((0,), dtype=np.float32)

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        """Add *chunks* and their unit-normalised *embeddings* to the index.

        Args:
            chunks: Chunks to index (length must equal ``embeddings.shape[0]``).
            embeddings: Float32 array of shape ``(len(chunks), dim)``.
        """
        if len(chunks) != embeddings.shape[0]:
            raise ValueError(
                f"chunks length {len(chunks)} != embeddings rows {embeddings.shape[0]}"
            )
        if not chunks:
            return

        # Normalise in case the caller hasn't done so
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        normed = (embeddings / norms).astype(np.float32)

        self._chunks.extend(chunks)
        if self._matrix.ndim == 1:
            self._matrix = normed
        else:
            self._matrix = np.vstack([self._matrix, normed])

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        """Retrieve the *top_k* chunks most similar to *query_vec*.

        Args:
            query_vec: 1-D float32 vector (will be normalised internally).
            top_k: Maximum number of results to return.

        Returns:
            List of :class:`SearchResult` sorted by descending score.
        """
        if not self._chunks:
            return []

        q = query_vec.astype(np.float32).ravel()
        q_norm = np.linalg.norm(q)
        if q_norm > 0:
            q = q / q_norm

        scores: np.ndarray = self._matrix @ q  # cosine similarity (dot product of unit vecs)
        k = min(top_k, len(self._chunks))
        top_indices = np.argpartition(scores, -k)[-k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        return [
            SearchResult(chunk=self._chunks[i], score=float(scores[i]))
            for i in top_indices
        ]


# ---------------------------------------------------------------------------
# Optional Chroma backend (lazy import)
# ---------------------------------------------------------------------------


class ChromaStore:
    """Persistent vector store backed by ChromaDB.

    Raises ``ImportError`` at instantiation time if ``chromadb`` is absent.
    The interface mirrors :class:`VectorStore`.
    """

    def __init__(self, collection_name: str = "repo_rag", persist_dir: str | None = None) -> None:
        try:
            import chromadb  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "chromadb is required for ChromaStore. Install it with: pip install chromadb"
            ) from exc

        if persist_dir:
            self._client = chromadb.PersistentClient(path=persist_dir)
        else:
            self._client = chromadb.EphemeralClient()

        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._chunks: list[Chunk] = []

    def __len__(self) -> int:
        return self._collection.count()

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        """Add chunks to the Chroma collection."""
        if not chunks:
            return
        ids = [f"{c.source}:{c.start_line}" for c in chunks]
        docs = [c.text for c in chunks]
        metas = [{"source": c.source, "start_line": c.start_line, "end_line": c.end_line} for c in chunks]
        self._collection.add(
            ids=ids,
            documents=docs,
            embeddings=embeddings.tolist(),
            metadatas=metas,
        )
        self._chunks.extend(chunks)

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        """Query the Chroma collection."""
        results = self._collection.query(
            query_embeddings=[query_vec.tolist()],
            n_results=min(top_k, len(self)),
        )
        out: list[SearchResult] = []
        if not results["ids"] or not results["ids"][0]:
            return out
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
            strict=False,
        ):
            chunk = Chunk(
                text=doc,
                source=meta["source"],
                start_line=int(meta["start_line"]),
                end_line=int(meta["end_line"]),
            )
            out.append(SearchResult(chunk=chunk, score=1.0 - dist))
        return out
