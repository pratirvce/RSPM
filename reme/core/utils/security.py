"""Security helpers for bind address, auth, and workspace path confinement."""

from __future__ import annotations

import hmac
import os
import re
from pathlib import Path

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_WORKSPACE_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def env_flag(name: str) -> bool:
    """Return True when an environment flag is set to a truthy value."""
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def api_token() -> str:
    """Return the configured service API token, if any."""
    return os.getenv("REME_API_TOKEN", "").strip()


def unsafe_tools_enabled() -> bool:
    """Return True when shell/code execution tools are explicitly enabled."""
    return env_flag("REME_ENABLE_UNSAFE_TOOLS")


def is_loopback_host(host: str | None) -> bool:
    """Return True when the bind host is limited to the local machine."""
    return (host or "").strip().lower() in LOOPBACK_HOSTS


def assert_safe_bind(host: str | None, service_name: str) -> None:
    """Refuse a non-loopback bind unless an API token is configured."""
    if is_loopback_host(host):
        return
    if api_token():
        return
    raise RuntimeError(
        f"Refusing to bind {service_name} to {host!r} without REME_API_TOKEN. "
        "Keep the service on 127.0.0.1, or set REME_API_TOKEN before exposing it.",
    )


def workspace_root() -> Path:
    """Return the confined workspace directory, creating it if needed."""
    configured = os.getenv("REME_WORKSPACE_ROOT", "").strip()
    root = Path(configured).expanduser() if configured else Path.cwd() / "workspace"
    resolved = root.resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def confine_path(user_path: str | Path, *, must_exist: bool = False) -> Path:
    """Resolve a caller path and reject anything outside the workspace root."""
    if user_path is None or str(user_path).strip() == "":
        raise ValueError("path cannot be empty")

    root = workspace_root()
    raw = Path(str(user_path)).expanduser()
    candidate = raw if raw.is_absolute() else (root / raw)
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"path escapes workspace root: {user_path}") from exc

    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"path not found: {resolved}")
    return resolved


def confine_dir(user_path: str | Path | None, default_name: str = "working_memory") -> Path:
    """Resolve a directory inside the workspace, using a default when empty."""
    if user_path is None or str(user_path).strip() == "":
        path = workspace_root() / default_name
        path.mkdir(parents=True, exist_ok=True)
        return path
    resolved = confine_path(user_path)
    resolved.mkdir(parents=True, exist_ok=True)
    if not resolved.is_dir():
        raise ValueError(f"path is not a directory: {resolved}")
    return resolved


def safe_filename(name: str | None) -> str:
    """Return a single path segment that cannot traverse directories."""
    cleaned = _SAFE_NAME.sub("_", (name or "").strip())[:128].strip("._")
    return cleaned or "unnamed"


def assert_workspace_id(workspace_id: str | None) -> str:
    """Reject workspace IDs that could be used as filesystem paths."""
    value = (workspace_id or "").strip()
    if not _WORKSPACE_ID.fullmatch(value):
        raise ValueError("workspace_id must be 1-128 characters of letters, digits, '.', '_' or '-'")
    return value


def token_matches(provided: str | None) -> bool:
    """Compare a bearer token using a constant-time check."""
    expected = api_token()
    if not expected:
        return True
    if not provided:
        return False
    return hmac.compare_digest(provided, expected)


def extract_bearer_token(authorization: str | None) -> str:
    """Extract a bearer token from an Authorization header."""
    if not authorization:
        return ""
    scheme, _, value = authorization.partition(" ")
    if scheme.lower() != "bearer":
        return ""
    return value.strip()


def cors_origins() -> list[str]:
    """Return the configured CORS origins, defaulting to local browser origins."""
    raw = os.getenv("REME_CORS_ORIGINS", "http://127.0.0.1,http://localhost").strip()
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or ["http://127.0.0.1", "http://localhost"]
