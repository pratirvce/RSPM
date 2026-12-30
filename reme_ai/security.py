"""RSPM security helpers and runtime hardening for FlowLLM services."""

from __future__ import annotations

from reme.core.utils.security import (
    api_token,
    assert_safe_bind,
    assert_workspace_id,
    confine_dir,
    confine_path,
    cors_origins,
    extract_bearer_token,
    is_loopback_host,
    safe_filename,
    token_matches,
    unsafe_tools_enabled,
    workspace_root,
)

__all__ = [
    "api_token",
    "assert_safe_bind",
    "assert_workspace_id",
    "confine_dir",
    "confine_path",
    "cors_origins",
    "extract_bearer_token",
    "harden_fastapi_app",
    "is_loopback_host",
    "patch_flowllm_services",
    "safe_filename",
    "token_matches",
    "unsafe_tools_enabled",
    "workspace_root",
]

_PATCHED = False


def harden_fastapi_app(app) -> None:
    """Replace open CORS with local origins and require a bearer token when set."""
    from fastapi import Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse

    app.user_middleware = [middleware for middleware in app.user_middleware if middleware.cls is not CORSMiddleware]
    origins = cors_origins()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=origins != ["*"],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.middleware("http")
    async def require_api_token(request: Request, call_next):
        if request.url.path in {"/health", "/docs", "/openapi.json", "/redoc"}:
            return await call_next(request)
        if not api_token():
            return await call_next(request)
        provided = extract_bearer_token(request.headers.get("authorization"))
        if not token_matches(provided):
            return JSONResponse({"detail": "unauthorized"}, status_code=401)
        return await call_next(request)

    app.middleware_stack = app.build_middleware_stack()


def _patch_http_service(http_service_cls) -> None:
    original_init = http_service_cls.__init__
    original_run = http_service_cls.run

    def wrapped_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if getattr(self, "app", None) is not None:
            harden_fastapi_app(self.app)

    def wrapped_run(self):
        host = getattr(getattr(self, "service_config", None), "http", None)
        assert_safe_bind(getattr(host, "host", None), "HTTP")
        return original_run(self)

    http_service_cls.__init__ = wrapped_init
    http_service_cls.run = wrapped_run


def _patch_mcp_service(mcp_service_cls) -> None:
    original_run = mcp_service_cls.run

    def wrapped_run(self):
        cfg = getattr(getattr(self, "service_config", None), "mcp", None)
        transport = getattr(cfg, "transport", "stdio")
        if transport != "stdio":
            assert_safe_bind(getattr(cfg, "host", None), "MCP")
        return original_run(self)

    mcp_service_cls.run = wrapped_run


def patch_flowllm_services() -> None:
    """Apply bind, CORS, and auth hardening to FlowLLM HTTP/MCP services."""
    global _PATCHED  # pylint: disable=global-statement
    if _PATCHED:
        return
    try:
        from flowllm.core.service.http_service import HttpService
        from flowllm.core.service.mcp_service import MCPService
    except ImportError:
        return

    _patch_http_service(HttpService)
    _patch_mcp_service(MCPService)
    _PATCHED = True
