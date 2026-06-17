# Sample App

A minimal demo application used as a test fixture for repo-rag-agent.

## Overview

This sample repository contains:

- `auth.py` — password hashing and token generation using Python's `hashlib` and `secrets`.
- `utils.js` — client-side utility functions for DOM manipulation and API calls.
- `config.py` — application configuration loaded from environment variables.

## Authentication

Authentication is handled via salted SHA-256 password hashes.  Tokens are
generated using `secrets.token_urlsafe` for cryptographic security.

## Configuration

Set the following environment variables before starting the server:

| Variable       | Default     | Description                  |
|----------------|-------------|------------------------------|
| `APP_HOST`     | `127.0.0.1` | Bind address                 |
| `APP_PORT`     | `8000`      | Listening port               |
| `SECRET_KEY`   | (required)  | HMAC signing key             |
| `DATABASE_URL` | (required)  | PostgreSQL connection string |
