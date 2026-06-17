"""Optional Langfuse tracing.

By default a no-op tracer is returned.  When ``langfuse`` is installed *and*
the ``LANGFUSE_PUBLIC_KEY`` / ``LANGFUSE_SECRET_KEY`` environment variables are
set, a real :class:`LangfuseTracer` is returned by :func:`get_tracer`.
"""

from __future__ import annotations

import os
from typing import Any, Protocol, runtime_checkable

# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class Tracer(Protocol):
    """Minimal tracing interface."""

    def start_span(self, name: str, **kwargs: Any) -> Any:
        """Begin a named trace span; returns an opaque span object."""
        ...

    def end_span(self, span: Any, output: Any = None) -> None:
        """End *span*, optionally recording *output*."""
        ...

    def flush(self) -> None:
        """Flush any buffered events to the backend."""
        ...


# ---------------------------------------------------------------------------
# No-op tracer (default)
# ---------------------------------------------------------------------------


class NoOpTracer:
    """Tracer that does nothing — zero overhead, zero dependencies."""

    def start_span(self, name: str, **kwargs: Any) -> None:  # noqa: ARG002
        return None

    def end_span(self, span: Any, output: Any = None) -> None:  # noqa: ARG002
        pass

    def flush(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Langfuse tracer (lazy import)
# ---------------------------------------------------------------------------


class LangfuseTracer:
    """Tracer backed by the Langfuse SDK.

    Raises ``ImportError`` if ``langfuse`` is absent, or ``RuntimeError`` if
    the required environment variables are not set.
    """

    def __init__(self) -> None:
        try:
            import langfuse  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "langfuse is required for LangfuseTracer. Install it with: pip install langfuse"
            ) from exc

        public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
        secret_key = os.environ.get("LANGFUSE_SECRET_KEY")
        host = os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com")

        if not public_key or not secret_key:
            raise RuntimeError(
                "LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY environment variables must be set."
            )

        self._lf = langfuse.Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            host=host,
        )

    def start_span(self, name: str, **kwargs: Any) -> Any:
        trace = self._lf.trace(name=name, **kwargs)
        return trace

    def end_span(self, span: Any, output: Any = None) -> None:
        if output is not None:
            span.update(output=str(output))

    def flush(self) -> None:
        self._lf.flush()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def get_tracer(force_noop: bool = False) -> Tracer:
    """Return an appropriate tracer.

    Returns a :class:`LangfuseTracer` when ``langfuse`` is installed *and*
    ``LANGFUSE_PUBLIC_KEY`` is set; otherwise returns :class:`NoOpTracer`.

    Args:
        force_noop: If ``True``, always return :class:`NoOpTracer`.

    Returns:
        A :class:`Tracer` instance.
    """
    if force_noop:
        return NoOpTracer()

    if not os.environ.get("LANGFUSE_PUBLIC_KEY"):
        return NoOpTracer()

    try:
        return LangfuseTracer()
    except (ImportError, RuntimeError):
        return NoOpTracer()
