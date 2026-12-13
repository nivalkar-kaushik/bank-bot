"""Where the agents' tools come from: in-process functions, or the MCP server.

BANKBOT_TOOLS=local (default): the tools in app/agent/tools.py run inside this process
and get customer_id injected by code.

BANKBOT_TOOLS=mcp: for each request, open_toolbox() connects to the MCP server with
the customer's own login token, runs tools/list, and wraps every listed tool as a
LangChain tool whose call is a tools/call to the server. The server reads the
customer from the token, so no customer id is sent.

Either way the agents get a toolbox: a dict from tool name to tool. Each agent graph
declares which tool names it may use and looks them up in the toolbox it is given.
"""

import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

import httpx2
from langchain_core.tools import BaseTool, StructuredTool
from mcp import Client, MCPError
from mcp.client.streamable_http import streamable_http_client
from mcp_types import CallToolResult, Tool

from app.agent.tools import TOOLS

ToolSource = Literal["local", "mcp"]

TOOL_SOURCE: ToolSource = "mcp" if os.getenv("BANKBOT_TOOLS", "local") == "mcp" else "local"
MCP_URL = os.getenv(
    "BANKBOT_MCP_URL",
    f"http://{os.getenv('BANKBOT_MCP_HOST', '127.0.0.1')}:{os.getenv('BANKBOT_MCP_PORT', '8001')}/mcp",
)

Toolbox = dict[str, BaseTool]
LOCAL_TOOLBOX: Toolbox = {t.name: t for t in TOOLS}


class ToolServerError(Exception):
    """The MCP server could not be reached or refused the connection.

    Raised instead of being reported to the model: the model cannot fix an
    unreachable server, so the request fails with 503.
    """


def connect(token: str | None) -> Client:
    """An MCP client for MCP_URL that sends the token as a Bearer token."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    http = httpx2.AsyncClient(headers=headers, timeout=httpx2.Timeout(30, read=300))
    return Client(streamable_http_client(MCP_URL, http_client=http))


def result_text(result: CallToolResult) -> str:
    """A tools/call result as the text the model reads. Errors use the same
    {"error": ...} shape as the local tools."""
    text = " ".join(getattr(block, "text", "") for block in result.content)
    if result.is_error:
        return json.dumps({"error": text})
    if result.structured_content is not None:
        return json.dumps(result.structured_content)
    return text


def _as_langchain_tool(client: Client, listed: Tool) -> StructuredTool:
    """Wrap one tool from tools/list so a LangGraph agent can bind and call it.

    The model sees the server's own name, description and input schema.
    """

    async def call(customer_id: int | None = None, **arguments: object) -> str:
        # run_tool_call adds customer_id for the local tools. The MCP server takes the
        # customer from the Bearer token, so the id is dropped here and never sent.
        try:
            result = await client.call_tool(listed.name, arguments)
        except (MCPError, httpx2.HTTPError) as exc:
            raise ToolServerError(f"MCP server failed on {listed.name}") from exc
        return result_text(result)

    return StructuredTool(
        name=listed.name,
        description=listed.description or "",
        args_schema=listed.input_schema,
        coroutine=call,
    )


def _single(group: BaseExceptionGroup) -> BaseException:
    """The one exception inside nested single-member groups, or the group itself."""
    exc: BaseException = group
    while isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1:
        exc = exc.exceptions[0]
    return exc


@asynccontextmanager
async def mcp_toolbox(token: str) -> AsyncIterator[Toolbox]:
    """Connect to the MCP server as the token's customer and yield its tools.

    The connection stays open for the whole request, so every tool call reuses it.
    """
    try:
        async with connect(token) as client:
            listed = (await client.list_tools()).tools
            toolbox = {t.name: _as_langchain_tool(client, t) for t in listed}
            missing = sorted(LOCAL_TOOLBOX.keys() - toolbox.keys())
            if missing:
                raise ToolServerError(f"MCP server does not offer: {', '.join(missing)}")
            yield toolbox
    except BaseExceptionGroup as group:
        # The MCP client runs its transport in a task group, which wraps every exception
        # raised while the connection is open, including ones from the agent itself
        # (Ollama unreachable, step limit). Unwrap them so callers see the original.
        inner = _single(group)
        if isinstance(inner, (MCPError, httpx2.HTTPError)):
            raise ToolServerError("MCP server is not reachable") from inner
        raise inner from None
    except (MCPError, httpx2.HTTPError) as exc:
        raise ToolServerError("MCP server is not reachable") from exc


def tool_source(toolbox: Toolbox | None) -> ToolSource:
    """Which kind of toolbox this is, for the trace."""
    return "local" if toolbox is None or toolbox is LOCAL_TOOLBOX else "mcp"


@asynccontextmanager
async def open_toolbox(token: str, source: ToolSource = TOOL_SOURCE) -> AsyncIterator[Toolbox]:
    """The toolbox for one request: the in-process tools, or the MCP server's."""
    if source == "mcp":
        async with mcp_toolbox(token) as toolbox:
            yield toolbox
    else:
        yield LOCAL_TOOLBOX
