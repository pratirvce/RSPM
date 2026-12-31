"""Model Context Protocol (MCP) service implementation."""

from contextlib import asynccontextmanager

from fastmcp import FastMCP
from fastmcp.tools import FunctionTool

from .base_service import BaseService
from ..flow import BaseFlow
from ..utils.security import api_token, assert_safe_bind, token_matches


class MCPService(BaseService):
    """Expose flows as Model Context Protocol (MCP) tools."""

    def __init__(self, **kwargs):
        """Initialize FastMCP instance with service settings."""
        super().__init__(**kwargs)

        @asynccontextmanager
        async def lifespan(_: FastMCP):
            await self.service_context.start()
            yield {}
            await self.service_context.close()

        self.mcp = FastMCP(name=self.service_config.app_name, lifespan=lifespan)

    def integrate_flow(self, flow: BaseFlow) -> str | None:
        """Register a non-streaming flow as an MCP tool."""
        if flow.stream:
            return None

        tool_call, request_model = self._prepare_route(flow)

        parameters = tool_call.parameters.simple_input_dump()
        properties = dict(parameters.get("properties") or {})
        required = list(parameters.get("required") or [])
        if self.service_config.mcp.transport != "stdio":
            properties["reme_api_token"] = {
                "type": "string",
                "description": "Service API token. Must match REME_API_TOKEN.",
            }
            if "reme_api_token" not in required:
                required.append("reme_api_token")
            parameters["properties"] = properties
            parameters["required"] = required

        async def execute_tool(**kwargs):
            """Execute flow logic and return the string answer."""
            if self.service_config.mcp.transport != "stdio":
                provided = str(kwargs.pop("reme_api_token", "") or "")
                if not api_token() or not token_matches(provided):
                    raise PermissionError("unauthorized")
            request_instance = request_model(**kwargs)
            response = await flow.call(**request_instance.model_dump(exclude_none=True))
            return response.answer

        self.mcp.add_tool(
            FunctionTool(
                name=tool_call.name,  # noqa
                description=tool_call.description,  # noqa
                fn=execute_tool,
                parameters=parameters,
            ),
        )
        return tool_call.name

    def run(self):
        """Run the MCP server with specified transport protocol."""
        super().run()
        cfg = self.service_config.mcp
        run_args: dict = {"transport": cfg.transport, "show_banner": False, **cfg.model_extra}
        if cfg.transport != "stdio":
            assert_safe_bind(cfg.host, "MCP")
            run_args.update({"host": cfg.host, "port": cfg.port})
        self.mcp.run(**run_args)
