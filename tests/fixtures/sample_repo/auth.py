"""Authentication utilities for the sample app."""

import hashlib
import secrets


def hash_password(password: str) -> str:
    """Return a salted SHA-256 hash of *password*."""
    salt = secrets.token_hex(16)
    digest = hashlib.sha256(f"{salt}:{password}".encode()).hexdigest()
    return f"{salt}:{digest}"


def verify_password(password: str, hashed: str) -> bool:
    """Return True if *password* matches *hashed*."""
    parts = hashed.split(":", 1)
    if len(parts) != 2:
        return False
    salt, digest = parts
    expected = hashlib.sha256(f"{salt}:{password}".encode()).hexdigest()
    return secrets.compare_digest(expected, digest)


def generate_token(length: int = 32) -> str:
    """Generate a cryptographically secure random token."""
    return secrets.token_urlsafe(length)
