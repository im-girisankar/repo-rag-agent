# repo-rag-agent

> **Chat with any Git repository.** Index a codebase, ask questions in natural language,
> get answers grounded in — and citing — the actual source files.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Status](https://img.shields.io/badge/tests-58%20passing-brightgreen)

An agentic RAG system built on a **LangGraph** retrieve→answer state machine, with
**Langfuse** tracing and a pluggable LLM/embedder/vector-store design. The core runs with
zero heavy dependencies (deterministic embedder + stub LLM) so it's fully testable offline;
swap in a real LLM and embedder for production answers.

## Why it's built this way
Every heavy dependency (LangGraph, OpenAI, sentence-transformers, Chroma, Langfuse, FastAPI)
is **optional and lazily imported**. That means:
- the whole pipeline is unit-tested on `numpy` alone — no API keys, no network, **58 tests**;
- the agentic control flow is a *real* compiled LangGraph `StateGraph` when langgraph is
  installed (not a passthrough) — verified by `tests/test_langgraph.py`;
- you can run a live demo in one command before installing anything.

## Architecture

```mermaid
flowchart LR
    R[Git repo] --> I["ingest.py<br/>walk + chunk (file, lines)"]
    I --> E["embed.py<br/>Embedder: LocalHash / OpenAI / SBERT"]
    E --> V["store.py<br/>VectorStore: numpy cosine / Chroma"]
    Q[Question] --> G
    V --> G["agent.py — LangGraph StateGraph"]
    subgraph G [retrieve → answer]
      RT[retrieve node] --> AN[answer node]
    end
    G --> A["answer + citations[]"]
    G -.-> T["trace.py<br/>Langfuse (optional)"]
```

## Quickstart

### Zero dependencies (stub LLM + hash embedder)
```bash
pip install -e .            # core needs only numpy
python -m repo_rag.cli index ./some/repo
python -m repo_rag.cli ask  ./some/repo "How does authentication work?"
pytest                      # 58 passing; langgraph test auto-skips if absent
```
The stub path proves the plumbing and is what CI runs. The answer text is deterministic and
clearly labelled `[StubLLM]` — it is **not** a real model response.

### Real answers (OpenAI + a real embedder)
```bash
pip install -e ".[llm,embeddings]"
export OPENAI_API_KEY=sk-...
python -m repo_rag.cli ask ./some/repo "What does the ingest module do and where are its tests?"
```

### Real LangGraph + tracing
```bash
pip install -e ".[llm,tracing]"     # langgraph + langfuse
# build_agent(..., use_langgraph=True) runs the compiled StateGraph;
# set LANGFUSE_* env vars to trace each node.
```

## How it works
1. **Ingest** — walk the repo (skipping `.git`, `node_modules`, binaries), chunk files into
   overlapping line windows (50 lines / 10 overlap), tagging each chunk with its file + line range.
2. **Embed** — `LocalHashEmbedder` (deterministic char-3-gram hashing → 256-d L2-normalized
   vectors, numpy-only) for tests/demo; `OpenAIEmbedder` / `SentenceTransformerEmbedder` for real use.
3. **Retrieve** — cosine top-k over the `VectorStore` (numpy core, optional Chroma backend).
4. **Answer** — a LangGraph `retrieve → answer` graph calls the LLM with the retrieved context;
   citations are the deduplicated source files of the retrieved chunks.

## Honest limits
- The default `LocalHashEmbedder` captures lexical overlap, not semantics — retrieval quality on
  large repos needs a real embedding model. It exists to make the system testable and offline.
- The `StubLLM` does not understand code; it composes a deterministic, clearly-labelled placeholder.

## Project layout
```
src/repo_rag/  ingest.py  embed.py  store.py  agent.py  trace.py  api.py  cli.py
tests/         test_ingest / test_embed / test_store / test_agent / test_trace / test_langgraph
```

## License
MIT — see [LICENSE](LICENSE).
