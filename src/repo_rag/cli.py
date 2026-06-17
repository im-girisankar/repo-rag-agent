"""Command-line interface for repo-rag-agent.

Usage::

    python -m repo_rag.cli index <repo_path>
    python -m repo_rag.cli ask   <repo_path> "How does auth work?"

Or via the installed entry-point::

    repo-rag index <repo_path>
    repo-rag ask   <repo_path> "How does auth work?"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _build_index(repo_path: Path) -> tuple[object, object]:
    """Ingest and index *repo_path*, returning ``(store, embedder)``."""
    from repo_rag.embed import get_embedder
    from repo_rag.ingest import ingest_repo

    print(f"Ingesting repository: {repo_path}", file=sys.stderr)
    chunks = ingest_repo(repo_path)
    if not chunks:
        print("ERROR: no indexable files found.", file=sys.stderr)
        sys.exit(1)
    print(f"  {len(chunks)} chunks from {len({c.source for c in chunks})} files", file=sys.stderr)

    backend = "local"
    embedder = get_embedder(backend)
    texts = [c.text for c in chunks]

    print(f"Embedding with backend={backend!r} ...", file=sys.stderr)

    from repo_rag.store import VectorStore as VS

    store = VS()
    vecs = embedder.embed(texts)
    store.add(chunks, vecs)
    print(f"  Index built: {len(store)} vectors", file=sys.stderr)
    return store, embedder


def cmd_index(args: argparse.Namespace) -> None:
    """``index`` sub-command: ingest a repo and report statistics."""
    repo_path = Path(args.repo_path).resolve()
    if not repo_path.exists():
        print(f"ERROR: path does not exist: {repo_path}", file=sys.stderr)
        sys.exit(1)
    _build_index(repo_path)
    print("Done. (Index is in-memory; use the API server for persistence.)")


def cmd_ask(args: argparse.Namespace) -> None:
    """``ask`` sub-command: answer a question about the repo."""
    repo_path = Path(args.repo_path).resolve()
    if not repo_path.exists():
        print(f"ERROR: path does not exist: {repo_path}", file=sys.stderr)
        sys.exit(1)

    store, embedder = _build_index(repo_path)

    from repo_rag.agent import build_agent

    agent = build_agent(store=store, embedder=embedder, top_k=args.top_k)  # type: ignore[arg-type]
    print(f"\nQuestion: {args.question}\n", file=sys.stderr)
    result = agent.run(args.question)

    if args.json:
        print(json.dumps({"answer": result.answer, "citations": result.citations}, indent=2))
    else:
        print("Answer:")
        print(result.answer)
        print("\nCitations:")
        for c in result.citations:
            print(f"  - {c}")


def build_parser() -> argparse.ArgumentParser:
    """Construct and return the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="repo-rag",
        description="Chat with any Git repository using agentic RAG.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # index
    p_index = sub.add_parser("index", help="Ingest a repository and report statistics.")
    p_index.add_argument("repo_path", help="Path to the repository root.")

    # ask
    p_ask = sub.add_parser("ask", help="Ask a question about a repository.")
    p_ask.add_argument("repo_path", help="Path to the repository root.")
    p_ask.add_argument("question", help="Natural-language question.")
    p_ask.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve.")
    p_ask.add_argument("--json", action="store_true", help="Output JSON instead of plain text.")

    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry-point for the CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "index":
        cmd_index(args)
    elif args.command == "ask":
        cmd_ask(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
