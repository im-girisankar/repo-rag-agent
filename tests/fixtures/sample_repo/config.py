"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    """Immutable application configuration."""

    host: str
    port: int
    secret_key: str
    database_url: str
    debug: bool


def load_config() -> Config:
    """Load and validate configuration from environment variables.

    Raises:
        RuntimeError: If any required variable is missing.
    """
    missing: list[str] = []
    secret_key = os.environ.get("SECRET_KEY", "")
    database_url = os.environ.get("DATABASE_URL", "")

    if not secret_key:
        missing.append("SECRET_KEY")
    if not database_url:
        missing.append("DATABASE_URL")

    if missing:
        raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")

    return Config(
        host=os.environ.get("APP_HOST", "127.0.0.1"),
        port=int(os.environ.get("APP_PORT", "8000")),
        secret_key=secret_key,
        database_url=database_url,
        debug=os.environ.get("DEBUG", "false").lower() in {"1", "true", "yes"},
    )
