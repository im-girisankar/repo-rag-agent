"""Agentic RAG orchestration: router -> retrieve -> answer.

A plain-Python fallback orchestration runs without any extra dependencies.
A real LangGraph wiring is available when ``langgraph`` is installed and an LLM
backend is configured.

Usage (zero deps)::

    from repo_rag.agent import build_agent, StubLLM
    from repo_rag.embed import LocalHashEmbedder
    from repo_rag.store import VectorStore

    agent = build_agent(store=store, embedder=embedder, llm=StubLLM())
    result = agent.run("How does authentication work?")
    print(result.answer)
    print(result.citations)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Protocol, TypedDict, runtime_checkable

import numpy as np

from repo_rag.embed import Embedder, LocalHashEmbedder
from repo_rag.store import SearchResult, VectorStore

# ---------------------------------------------------------------------------
# LLM Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class LLM(Protocol):
    """Anything that turns (question, context) into an answer string."""

    def complete(self, question: str, context: str) -> str:
        """Generate an answer given the question and retrieved context."""
        ...


# ---------------------------------------------------------------------------
# StubLLM — deterministic, no network
# ---------------------------------------------------------------------------


class StubLLM:
    """Deterministic stub LLM for tests and zero-dependency demos.

    Produces a reproducible answer that references each retrieved source file.
    """

    def complete(self, question: str, context: str) -> str:
        # Extract source paths mentioned in the context header lines
        sources: list[str] = []
        for line in context.splitlines():
            if line.startswith("### "):
                src = line.removeprefix("### ").strip()
                if src and src not in sources:
                    sources.append(src)
        source_list = ", ".join(sources) if sources else "(no context)"
        return (
            f"[StubLLM] Based on the retrieved context from {source_list}, "
            f"here is a deterministic answer to: {question!r}. "
            "Install a real LLM backend (e.g. openai) for a meaningful response."
        )


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentResult:
    """The output of a RAG agent run."""

    answer: str
    citations: list[str] = field(default_factory=list)
    retrieved: list[SearchResult] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Plain-Python RAG pipeline (no external deps)
# ---------------------------------------------------------------------------


def _build_context(results: list[SearchResult]) -> str:
    """Format retrieved chunks into a prompt-ready context block."""
    parts: list[str] = []
    for r in results:
        header = f"### {r.chunk.source} (lines {r.chunk.start_line}-{r.chunk.end_line})"
        parts.append(f"{header}\n{r.chunk.text}")
    return "\n\n".join(parts)


class SimpleRAGAgent:
    """Three-step RAG agent: embed query -> retrieve -> answer.

    Works without any optional library.
    """

    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        llm: LLM,
        top_k: int = 5,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._llm = llm
        self._top_k = top_k

    def run(self, question: str) -> AgentResult:
        """Run the RAG pipeline for *question*.

        Steps:
        1. **Route**: decide whether retrieval is needed (always yes for now).
        2. **Retrieve**: embed the question and fetch top-k chunks.
        3. **Answer**: call the LLM with question + context.

        Returns:
            :class:`AgentResult` with ``.answer`` and ``.citations``.
        """
        # 1. Retrieve
        q_vec: np.ndarray = self._embedder.embed([question])[0]
        results = self._store.search(q_vec, top_k=self._top_k)

        # 2. Build context
        context = _build_context(results)

        # 3. Answer
        answer = self._llm.complete(question, context)

        # Deduplicated citations in retrieval rank order
        seen: set[str] = set()
        citations: list[str] = []
        for r in results:
            if r.chunk.source not in seen:
                seen.add(r.chunk.source)
                citations.append(r.chunk.source)

        return AgentResult(answer=answer, citations=citations, retrieved=results)


# ---------------------------------------------------------------------------
# Optional LangGraph agent (lazy import)
# ---------------------------------------------------------------------------


class _GraphState(TypedDict):
    """State threaded through the LangGraph nodes."""

    question: str
    retrieved: list[SearchResult]
    context: str
    citations: list[str]
    answer: str


class LangGraphAgent:
    """A genuine LangGraph ``StateGraph``: ``retrieve -> answer``.

    Requires ``langgraph``. The graph nodes close over the store/embedder/llm and
    run the same retrieval+answer logic as :class:`SimpleRAGAgent`, but as a compiled
    state machine — so the agentic control flow is real, not a passthrough. Raises
    ``ImportError`` at instantiation if ``langgraph`` is absent.
    """

    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        llm: LLM,
        top_k: int = 5,
    ) -> None:
        try:
            from langgraph.graph import END, START, StateGraph
        except ImportError as exc:
            raise ImportError(
                "langgraph is required for LangGraphAgent. "
                "Install it with: pip install langgraph"
            ) from exc

        self._store = store
        self._embedder = embedder
        self._llm = llm
        self._top_k = top_k

        def retrieve_node(state: _GraphState) -> dict:
            q_vec = self._embedder.embed([state["question"]])[0]
            results = self._store.search(q_vec, top_k=self._top_k)
            seen: set[str] = set()
            citations: list[str] = []
            for r in results:
                if r.chunk.source not in seen:
                    seen.add(r.chunk.source)
                    citations.append(r.chunk.source)
            return {
                "retrieved": results,
                "context": _build_context(results),
                "citations": citations,
            }

        def answer_node(state: _GraphState) -> dict:
            return {"answer": self._llm.complete(state["question"], state["context"])}

        graph = StateGraph(_GraphState)
        graph.add_node("retrieve", retrieve_node)
        graph.add_node("answer", answer_node)
        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "answer")
        graph.add_edge("answer", END)
        self._app = graph.compile()

    def run(self, question: str) -> AgentResult:
        """Invoke the compiled LangGraph state machine for *question*."""
        final = self._app.invoke({"question": question})
        return AgentResult(
            answer=final["answer"],
            citations=final["citations"],
            retrieved=final["retrieved"],
        )


# ---------------------------------------------------------------------------
# Optional OpenAI LLM backend
# ---------------------------------------------------------------------------


class OpenAILLM:
    """LLM backed by the OpenAI chat completions API.

    Raises ``ImportError`` if ``openai`` is absent, or ``RuntimeError`` if
    ``OPENAI_API_KEY`` is not set.
    """

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        try:
            import openai  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "openai is required for OpenAILLM. Install it with: pip install openai"
            ) from exc
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY environment variable is not set.")
        self._client = openai.OpenAI(api_key=api_key)
        self._model = model

    def complete(self, question: str, context: str) -> str:
        system = (
            "You are a helpful code assistant. Answer the user's question about a codebase "
            "using ONLY the provided context. Cite specific files where relevant."
        )
        user = f"Context:\n{context}\n\nQuestion: {question}"
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return response.choices[0].message.content or ""


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_agent(
    store: VectorStore,
    embedder: Embedder | None = None,
    llm: LLM | None = None,
    top_k: int = 5,
    use_langgraph: bool = False,
) -> SimpleRAGAgent | LangGraphAgent:
    """Construct a RAG agent with sensible defaults.

    Args:
        store: Populated :class:`VectorStore` (or compatible store).
        embedder: Embedder to use; defaults to :class:`LocalHashEmbedder`.
        llm: LLM to use; defaults to :class:`StubLLM`.
        top_k: Number of chunks to retrieve per query.
        use_langgraph: If ``True`` and ``langgraph`` is installed, use
            :class:`LangGraphAgent`; otherwise fall back to :class:`SimpleRAGAgent`.

    Returns:
        A runnable agent.
    """
    if embedder is None:
        embedder = LocalHashEmbedder()
    if llm is None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if api_key:
            try:
                llm = OpenAILLM()
            except ImportError:
                llm = StubLLM()
        else:
            llm = StubLLM()

    if use_langgraph:
        try:
            return LangGraphAgent(store=store, embedder=embedder, llm=llm, top_k=top_k)
        except ImportError:
            pass

    return SimpleRAGAgent(store=store, embedder=embedder, llm=llm, top_k=top_k)
