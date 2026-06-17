"""FastAPI REST interface.

Import this module only when FastAPI is installed.  The module itself is a
lazy import target — it is never imported by the core package at startup.

Run with::

    uvicorn repo_rag.api:app --reload
"""

from __future__ import annotations

# FastAPI is an optional dependency; this module is only loaded on demand.
try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
except ImportError as _exc:
    raise ImportError(
        "fastapi and pydantic are required to use the API server. "
        "Install them with: pip install fastapi uvicorn"
    ) from _exc

from repo_rag.agent import AgentResult, build_agent
from repo_rag.embed import LocalHashEmbedder, get_embedder
from repo_rag.ingest import ingest_repo
from repo_rag.store import VectorStore

app = FastAPI(
    title="repo-rag-agent",
    description="Chat with any Git repository via agentic RAG.",
    version="0.1.0",
)


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class AskRequest(BaseModel):
    """POST /ask request body."""

    repo_path: str
    question: str
    embedder_backend: str = "local"
    top_k: int = 5


class AskResponse(BaseModel):
    """POST /ask response."""

    answer: str
    citations: list[str]


# ---------------------------------------------------------------------------
# In-memory index cache (keyed by repo_path)
# ---------------------------------------------------------------------------

_index_cache: dict[str, tuple[VectorStore, LocalHashEmbedder]] = {}


def _get_or_build_index(
    repo_path: str, embedder_backend: str
) -> tuple[VectorStore, object]:
    """Build (or return cached) index for *repo_path*."""
    cache_key = f"{repo_path}::{embedder_backend}"
    if cache_key in _index_cache:
        return _index_cache[cache_key]

    from pathlib import Path

    p = Path(repo_path)
    if not p.exists():
        raise FileNotFoundError(f"repo_path does not exist: {repo_path}")

    embedder = get_embedder(embedder_backend)
    chunks = ingest_repo(p)
    if not chunks:
        raise ValueError(f"No indexable files found under {repo_path}")

    store = VectorStore()
    texts = [c.text for c in chunks]
    vecs = embedder.embed(texts)
    store.add(chunks, vecs)

    _index_cache[cache_key] = (store, embedder)  # type: ignore[assignment]
    return store, embedder


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest) -> AskResponse:
    """Index the repo (cached) and answer the question."""
    try:
        store, embedder = _get_or_build_index(req.repo_path, req.embedder_backend)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    agent = build_agent(store=store, embedder=embedder, top_k=req.top_k)
    result: AgentResult = agent.run(req.question)
    return AskResponse(answer=result.answer, citations=result.citations)


@app.get("/health")
async def health() -> dict[str, str]:
    """Health check."""
    return {"status": "ok"}
