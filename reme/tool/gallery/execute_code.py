"""Code execution tool for running Python code dynamically.

This module provides an operation that can execute Python code strings
and return the output or error messages.
"""

from ...core.op import BaseTool
from ...core.schema import ToolCall

from ...core.utils import exec_code
from ...core.utils.security import unsafe_tools_enabled


class ExecuteCode(BaseTool):
    """Operation for executing Python code dynamically.

    This operation takes Python code as input, executes it in a safe context,
    and returns the output or any error messages that occur during execution.
    """

    def _build_tool_call(self) -> ToolCall:
        return ToolCall(
            **{
                "description": self.get_prompt("tool"),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "code",
                        },
                    },
                    "required": ["code"],
                },
            },
        )

    async def execute(self):
        self.execute_sync()

    def execute_sync(self):
        if not unsafe_tools_enabled():
            raise RuntimeError(
                "ExecuteCode is disabled. Set REME_ENABLE_UNSAFE_TOOLS=1 only in a trusted local environment.",
            )
        return exec_code(self.context.code)
