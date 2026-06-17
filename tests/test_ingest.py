"""Tests for repo_rag.ingest: file walking and chunking."""

from __future__ import annotations

from pathlib import Path

from repo_rag.ingest import chunk_file, ingest_repo, walk_repo


class TestWalkRepo:
    def test_finds_expected_files(self, sample_repo_path: Path) -> None:
        files = list(walk_repo(sample_repo_path))
        filenames = {f.name for f in files}
        assert "auth.py" in filenames
        assert "README.md" in filenames
        assert "utils.js" in filenames
        assert "config.py" in filenames

    def test_skips_pycache(self, tmp_path: Path) -> None:
        """__pycache__ directories must be pruned."""
        cache_dir = tmp_path / "__pycache__"
        cache_dir.mkdir()
        (cache_dir / "mod.cpython-311.pyc").write_bytes(b"\x00" * 10)
        (tmp_path / "main.py").write_text("x = 1\n")
        files = list(walk_repo(tmp_path))
        names = [f.name for f in files]
        assert "mod.cpython-311.pyc" not in names
        assert "main.py" in names

    def test_skips_dot_git(self, tmp_path: Path) -> None:
        git_dir = tmp_path / ".git"
        git_dir.mkdir()
        (git_dir / "config").write_text("[core]\n")
        (tmp_path / "readme.txt").write_text("hello\n")
        files = list(walk_repo(tmp_path))
        names = [f.name for f in files]
        assert "config" not in names
        assert "readme.txt" in names

    def test_skips_binary_files(self, tmp_path: Path) -> None:
        (tmp_path / "data.bin").write_bytes(b"\x00\xff\xfe" * 100)
        (tmp_path / "script.py").write_text("pass\n")
        files = list(walk_repo(tmp_path))
        names = [f.name for f in files]
        assert "data.bin" not in names
        assert "script.py" in names


class TestChunkFile:
    def test_produces_nonempty_chunks(self, sample_repo_path: Path) -> None:
        auth_py = sample_repo_path / "auth.py"
        chunks = chunk_file(auth_py)
        assert len(chunks) > 0

    def test_chunks_have_source_path(self, sample_repo_path: Path) -> None:
        auth_py = sample_repo_path / "auth.py"
        chunks = chunk_file(auth_py)
        for chunk in chunks:
            assert chunk.source, "chunk.source must not be empty"
            assert isinstance(chunk.source, str)

    def test_chunks_have_line_numbers(self, sample_repo_path: Path) -> None:
        auth_py = sample_repo_path / "auth.py"
        chunks = chunk_file(auth_py)
        for chunk in chunks:
            assert chunk.start_line >= 1
            assert chunk.end_line >= chunk.start_line

    def test_chunks_cover_all_lines(self, tmp_path: Path) -> None:
        """Every line in the file must appear in at least one chunk."""
        content = "\n".join(f"line {i}" for i in range(1, 101))
        f = tmp_path / "big.py"
        f.write_text(content)
        chunks = chunk_file(f, window=20, overlap=5)
        covered: set[int] = set()
        for ch in chunks:
            covered.update(range(ch.start_line, ch.end_line + 1))
        total_lines = len(content.splitlines())
        assert covered == set(range(1, total_lines + 1))

    def test_chunk_text_nonempty(self, sample_repo_path: Path) -> None:
        for fpath in walk_repo(sample_repo_path):
            chunks = chunk_file(fpath)
            for ch in chunks:
                assert ch.text.strip(), f"Empty chunk text in {fpath}"

    def test_relative_source_uses_forward_slashes(self, tmp_path: Path) -> None:
        sub = tmp_path / "subdir"
        sub.mkdir()
        f = sub / "mod.py"
        f.write_text("x = 1\n")
        chunks = chunk_file(f, root=tmp_path)
        assert all("\\" not in ch.source for ch in chunks)

    def test_chunk_file_returns_empty_for_missing_file(self, tmp_path: Path) -> None:
        missing = tmp_path / "does_not_exist.py"
        result = chunk_file(missing)
        assert result == []


class TestIngestRepo:
    def test_ingest_returns_chunks(self, sample_repo_path: Path) -> None:
        chunks = ingest_repo(sample_repo_path)
        assert len(chunks) > 0

    def test_all_sources_are_strings(self, sample_repo_path: Path) -> None:
        chunks = ingest_repo(sample_repo_path)
        for ch in chunks:
            assert isinstance(ch.source, str)

    def test_multiple_files_represented(self, sample_repo_path: Path) -> None:
        chunks = ingest_repo(sample_repo_path)
        sources = {ch.source for ch in chunks}
        # At least 3 of the 4 fixture files must appear
        assert len(sources) >= 3

    def test_ingest_uses_relative_paths(self, sample_repo_path: Path) -> None:
        chunks = ingest_repo(sample_repo_path)
        # No chunk should contain the absolute root prefix
        root_str = str(sample_repo_path).replace("\\", "/")
        for ch in chunks:
            assert not ch.source.startswith(root_str), (
                f"Source should be relative, got: {ch.source}"
            )
