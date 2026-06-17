# CLAUDE.md — repo-rag-agent

Rules that apply to every session in this repository.

## Core constraints

1. **Verify, don't claim.** Never say "done" or "it works" without actually running
   `pytest` and `ruff check src tests` and showing the output.
2. **No surprise imports.** Heavy LLM libraries (`langgraph`, `langchain`, `openai`,
   `sentence-transformers`, `chromadb`, `langfuse`, `fastapi`) must stay **optional**
   and **lazily imported** — never at module top-level in a way that makes `pytest`
   fail when the library is absent.
3. **Lock decisions.** When a design choice is made (chunking strategy, embedding
   dimension, etc.), note it here so future sessions don't silently reverse it.
4. **Numbers are load-bearing.** If you reference a chunk size, overlap, or dimension,
   ensure the actual code matches.
5. **No dead stubs in tested core.** `TODO`/`pass`/`raise NotImplementedError` are
   acceptable only in optional backends, not in code covered by `pytest`.

## Locked design decisions

| Decision | Value | Rationale |
|---|---|---|
| Chunk size | 50 lines | Small enough for fixture tests, large enough for real code |
| Chunk overlap | 10 lines | Preserves context across boundaries |
| Hash-embedder dimension | 256 | Deterministic, numpy-only, test-friendly |
| Hash-embedder n-gram | char 3-grams | Stable across Python versions |

## Optional backends

- **Real embedder**: `SentenceTransformerEmbedder` — needs `sentence-transformers`
- **Real LLM**: `OpenAILLM` — needs `openai` + `OPENAI_API_KEY`
- **Real agent graph**: `LangGraphAgent` — needs `langgraph` + LLM
- **Persistent store**: `ChromaStore` — needs `chromadb`
- **Tracing**: `LangfuseTracer` — needs `langfuse` + `LANGFUSE_*` env vars
- **API server**: `FastAPI` app in `api.py` — needs `fastapi` + `uvicorn`

## Running

```bash
# Zero-dependency demo (stub LLM, hash embedder)
python -m repo_rag.cli index ./my-repo
python -m repo_rag.cli ask  ./my-repo "How does authentication work?"

# With real LLM
OPENAI_API_KEY=sk-... python -m repo_rag.cli ask ./my-repo "What does ingest.py do?"
```
