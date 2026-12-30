"""HTTP service implementation using FastAPI."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from .base_service import BaseService
from ..flow import BaseFlow
from ..schema import Response
from ..utils.common_utils import execute_stream_task
from ..utils.security import (
    api_token,
    assert_safe_bind,
    cors_origins,
    extract_bearer_token,
    token_matches,
)


class HttpService(BaseService):
    """Expose flows via HTTP REST and SSE endpoints."""

    def __init__(self, **kwargs):
        """Initialize FastAPI app with CORS and health checks."""
        super().__init__(**kwargs)

        @asynccontextmanager
        async def lifespan(_: FastAPI):
            await self.service_context.start()
            yield
            await self.service_context.close()

        self.app = FastAPI(title=self.service_config.app_name, lifespan=lifespan)

        origins = cors_origins()
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=origins != ["*"],
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type"],
        )

        @self.app.middleware("http")
        async def require_api_token(request: Request, call_next):
            if request.url.path in {"/health", "/docs", "/openapi.json", "/redoc"}:
                return await call_next(request)
            if not api_token():
                return await call_next(request)
            provided = extract_bearer_token(request.headers.get("authorization"))
            if not token_matches(provided):
                return JSONResponse({"detail": "unauthorized"}, status_code=401)
            return await call_next(request)

        self.app.get("/health")(lambda: {"status": "healthy"})

    def _integrate_flow(self, flow: BaseFlow) -> str:
        """Register a standard flow as a POST endpoint."""
        tool_call, request_model = self._prepare_route(flow)

        async def execute_endpoint(request: request_model) -> Response:
            return await flow.call(**request.model_dump(exclude_none=True))

        self.app.post(
            path=f"/{tool_call.name}",
            response_model=Response,
            description=tool_call.description,
        )(execute_endpoint)
        return tool_call.name

    def _integrate_stream_flow(self, flow: BaseFlow) -> str:
        """Register a streaming flow as an SSE endpoint."""
        tool_call, request_model = self._prepare_route(flow)

        async def execute_stream_endpoint(request: request_model) -> StreamingResponse:
            stream_queue = asyncio.Queue()
            task = asyncio.create_task(flow.call(stream_queue=stream_queue, **request.model_dump(exclude_none=True)))

            async def generate_stream() -> AsyncGenerator[bytes, None]:
                async for chunk in execute_stream_task(
                    stream_queue=stream_queue,
                    task=task,
                    task_name=tool_call.name,
                    as_bytes=True,
                ):
                    yield chunk

            return StreamingResponse(generate_stream(), media_type="text/event-stream")

        self.app.post(f"/{tool_call.name}")(execute_stream_endpoint)
        return tool_call.name

    def integrate_flow(self, flow: BaseFlow) -> str | None:
        """Register a flow based on its streaming configuration."""
        return self._integrate_stream_flow(flow) if flow.stream else self._integrate_flow(flow)

    def run(self):
        """Start the Uvicorn server."""
        super().run()
        cfg = self.service_config.http
        assert_safe_bind(cfg.host, "HTTP")
        uvicorn.run(
            self.app,
            host=cfg.host,
            port=cfg.port,
            timeout_keep_alive=cfg.timeout_keep_alive,
            limit_concurrency=cfg.limit_concurrency,
            **cfg.model_extra,
        )
