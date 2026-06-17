"""Repository ingestion: walk files, chunk into overlapping line windows.

Tree-sitter is optional and loaded lazily; the default chunker is a pure-Python
sliding-window approach that works on any text file.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Skip patterns (mirrors common .gitignore conventions)
# ---------------------------------------------------------------------------

SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        "dist",
        "build",
        ".eggs",
        "venv",
        ".venv",
        "env",
        ".env",
        "site-packages",
    }
)

SKIP_EXTENSIONS: frozenset[str] = frozenset(
    {
        # Compiled / binary
        ".pyc",
        ".pyo",
        ".so",
        ".dll",
        ".dylib",
        ".exe",
        ".bin",
        ".o",
        ".obj",
        # Media
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".ico",
        ".svg",
        ".mp3",
        ".mp4",
        ".wav",
        # Archives
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        # Data blobs
        ".pkl",
        ".parquet",
        ".arrow",
        ".npy",
        ".npz",
        ".h5",
        ".hdf5",
        ".db",
        ".sqlite",
        # Fonts / docs
        ".pdf",
        ".ttf",
        ".otf",
        ".woff",
        ".woff2",
    }
)

# Maximum file size to read (bytes) — skip larger files to avoid OOM
MAX_FILE_BYTES: int = 512 * 1024  # 512 KB


@dataclass(frozen=True, slots=True)
class Chunk:
    """A contiguous slice of a source file."""

    text: str
    source: str  # absolute or repo-relative file path
    start_line: int  # 1-based, inclusive
    end_line: int  # 1-based, inclusive


def _is_binary(path: Path) -> bool:
    """Heuristic binary check: read up to 8 KB and look for null bytes."""
    try:
        with path.open("rb") as fh:
            sample = fh.read(8192)
        return b"\x00" in sample
    except OSError:
        return True


def walk_repo(root: str | Path) -> Iterator[Path]:
    """Yield text files under *root*, skipping binary/ignored paths."""
    root = Path(root).resolve()
    for dirpath, dirnames, filenames in os.walk(root):
        # Prune ignored directories in-place so os.walk doesn't descend
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if fpath.suffix.lower() in SKIP_EXTENSIONS:
                continue
            if fpath.stat().st_size > MAX_FILE_BYTES:
                continue
            if _is_binary(fpath):
                continue
            yield fpath


def chunk_file(
    path: Path,
    *,
    window: int = 50,
    overlap: int = 10,
    root: Path | None = None,
) -> list[Chunk]:
    """Split *path* into overlapping line-window chunks.

    Args:
        path: File to chunk.
        window: Number of lines per chunk.
        overlap: Number of lines shared between consecutive chunks.
        root: If provided, store paths relative to *root*; otherwise absolute.

    Returns:
        List of :class:`Chunk` objects (empty if the file is unreadable).
    """
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    lines = text.splitlines(keepends=True)
    if not lines:
        return []

    source = str(path.relative_to(root)) if root else str(path)
    # Normalise to forward slashes for portability
    source = source.replace("\\", "/")

    chunks: list[Chunk] = []
    step = max(1, window - overlap)
    i = 0
    while i < len(lines):
        slice_lines = lines[i : i + window]
        chunk_text = "".join(slice_lines)
        start_line = i + 1  # 1-based
        end_line = i + len(slice_lines)  # 1-based, inclusive
        chunks.append(Chunk(text=chunk_text, source=source, start_line=start_line, end_line=end_line))
        if i + window >= len(lines):
            break
        i += step

    return chunks


def ingest_repo(
    root: str | Path,
    *,
    window: int = 50,
    overlap: int = 10,
) -> list[Chunk]:
    """Walk *root* and return all chunks across all files.

    Args:
        root: Path to the repository root.
        window: Lines per chunk.
        overlap: Overlap between consecutive chunks.

    Returns:
        Flat list of :class:`Chunk` objects.
    """
    root = Path(root).resolve()
    all_chunks: list[Chunk] = []
    for fpath in walk_repo(root):
        all_chunks.extend(chunk_file(fpath, window=window, overlap=overlap, root=root))
    return all_chunks


# ---------------------------------------------------------------------------
# Optional tree-sitter integration (lazy import — never required)
# ---------------------------------------------------------------------------


def _try_treesitter_chunk(path: Path, root: Path | None = None) -> list[Chunk] | None:
    """Attempt AST-aware chunking via tree-sitter; returns None if unavailable."""
    try:
        import tree_sitter  # noqa: F401  # lazy optional import
    except ImportError:
        return None

    # Minimal stub — a real implementation would query the AST for function
    # boundaries.  Return None to fall back to line-window chunking.
    return None


def chunk_file_smart(
    path: Path,
    *,
    window: int = 50,
    overlap: int = 10,
    root: Path | None = None,
) -> list[Chunk]:
    """Chunk a file with tree-sitter if available, else fall back to line windows."""
    result = _try_treesitter_chunk(path, root=root)
    if result is not None:
        return result
    return chunk_file(path, window=window, overlap=overlap, root=root)
