"""Security tests for bind policy, path confinement, and disabled exec tools."""

import importlib.util
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SECURITY_PATH = ROOT / "reme" / "core" / "utils" / "security.py"
EXECUTE_SHELL_PATH = ROOT / "reme" / "tool" / "gallery" / "execute_shell.py"
EXECUTE_CODE_PATH = ROOT / "reme" / "tool" / "gallery" / "execute_code.py"
HTTP_SERVICE_PATH = ROOT / "reme" / "core" / "service" / "http_service.py"
DEFAULT_YAML_PATH = ROOT / "reme_ai" / "config" / "default.yaml"


def load_security():
    spec = importlib.util.spec_from_file_location("rspm_security", SECURITY_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


security = load_security()


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("REME_WORKSPACE_ROOT", str(tmp_path / "workspace"))
    return Path(os.environ["REME_WORKSPACE_ROOT"])


def test_default_hosts_are_loopback():
    assert security.is_loopback_host("127.0.0.1")
    assert security.is_loopback_host("localhost")
    assert not security.is_loopback_host("0.0.0.0")


def test_tcp_bind_requires_token(monkeypatch):
    monkeypatch.delenv("REME_API_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="REME_API_TOKEN"):
        security.assert_safe_bind("0.0.0.0", "HTTP")
    with pytest.raises(RuntimeError, match="REME_API_TOKEN"):
        security.assert_safe_bind("127.0.0.1", "HTTP")


def test_tcp_bind_allowed_with_token(monkeypatch):
    monkeypatch.setenv("REME_API_TOKEN", "test-token")
    security.assert_safe_bind("0.0.0.0", "HTTP")
    security.assert_safe_bind("127.0.0.1", "HTTP")


def test_confine_path_allows_workspace_files(workspace):
    target = workspace / "notes.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("ok", encoding="utf-8")
    resolved = security.confine_path("notes.txt", must_exist=True)
    assert resolved == target.resolve()


def test_confine_path_rejects_escape(workspace):
    outside = workspace.parent / "secret.txt"
    outside.write_text("nope", encoding="utf-8")
    with pytest.raises(ValueError, match="escapes workspace"):
        security.confine_path(str(outside), must_exist=True)
    with pytest.raises(ValueError, match="escapes workspace"):
        security.confine_path("../secret.txt")


def test_safe_filename_strips_traversal():
    assert security.safe_filename("../../etc/passwd") == "etc_passwd"
    assert security.safe_filename("chat-1") == "chat-1"


def test_workspace_id_validation():
    assert security.assert_workspace_id("team_1") == "team_1"
    with pytest.raises(ValueError):
        security.assert_workspace_id("../etc")


def test_token_matches(monkeypatch):
    monkeypatch.setenv("REME_API_TOKEN", "abc123")
    assert security.token_matches("abc123")
    assert not security.token_matches("wrong")
    assert not security.token_matches("")
    monkeypatch.delenv("REME_API_TOKEN", raising=False)
    assert not security.token_matches("abc123")


def test_unsafe_tools_disabled_by_default(monkeypatch):
    monkeypatch.delenv("REME_ENABLE_UNSAFE_TOOLS", raising=False)
    assert not security.unsafe_tools_enabled()
    monkeypatch.setenv("REME_ENABLE_UNSAFE_TOOLS", "1")
    assert security.unsafe_tools_enabled()


def test_execute_tools_and_http_service_enforce_guards():
    shell_src = EXECUTE_SHELL_PATH.read_text(encoding="utf-8")
    code_src = EXECUTE_CODE_PATH.read_text(encoding="utf-8")
    http_src = HTTP_SERVICE_PATH.read_text(encoding="utf-8")
    yaml_src = DEFAULT_YAML_PATH.read_text(encoding="utf-8")

    assert "unsafe_tools_enabled()" in shell_src
    assert "unsafe_tools_enabled()" in code_src
    assert "assert_safe_bind" in http_src
    assert "allow_origins=[\"*\"]" not in http_src
    assert 'host: "127.0.0.1"' in yaml_src
    assert 'host: "0.0.0.0"' not in yaml_src
    assert 'transport: stdio' in yaml_src
    mcp_src = (ROOT / "reme" / "core" / "service" / "mcp_service.py").read_text(encoding="utf-8")
    assert "reme_api_token" in mcp_src
    assert "token_matches" in mcp_src
