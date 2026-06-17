"""Tests for repo_rag.trace: NoOpTracer and factory."""

from __future__ import annotations

from repo_rag.trace import NoOpTracer, Tracer, get_tracer


class TestNoOpTracer:
    def test_start_span_returns_none(self) -> None:
        tracer = NoOpTracer()
        span = tracer.start_span("test-span")
        assert span is None

    def test_end_span_does_not_raise(self) -> None:
        tracer = NoOpTracer()
        span = tracer.start_span("x")
        tracer.end_span(span, output="some output")  # must not raise

    def test_flush_does_not_raise(self) -> None:
        tracer = NoOpTracer()
        tracer.flush()  # must not raise

    def test_satisfies_tracer_protocol(self) -> None:
        tracer = NoOpTracer()
        assert isinstance(tracer, Tracer)


class TestGetTracer:
    def test_returns_noop_by_default(self, monkeypatch) -> None:
        monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
        tracer = get_tracer()
        assert isinstance(tracer, NoOpTracer)

    def test_force_noop(self, monkeypatch) -> None:
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
        tracer = get_tracer(force_noop=True)
        assert isinstance(tracer, NoOpTracer)

    def test_noop_when_langfuse_not_installed(self, monkeypatch) -> None:
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
        # langfuse isn't installed, so get_tracer must fall back to NoOp
        tracer = get_tracer()
        assert isinstance(tracer, NoOpTracer)
