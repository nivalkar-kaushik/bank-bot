"""A tool-calling agent written as a plain Python loop.

1. Send the conversation plus the tool schemas to the model.
2. If the reply contains tool_calls, run each tool, append the results as
   ToolMessages, and go back to step 1.
3. If the reply has no tool_calls, it is the final answer.
"""

import json

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool

from app.agent.mcp_client import ToolServerError
from app.agent.prompts import single_agent_prompt
from app.agent.tools import TOOLS
from app.llm import get_chat_model

MAX_LLM_CALLS = 6  # stops a model that keeps calling tools from looping forever


class AgentStepLimitError(Exception):
    pass


def _not_available(call: dict) -> str:
    return json.dumps({"error": f"Tool {call['name']} is not available"})


def _invalid_arguments(call: dict, exc: Exception) -> str:
    return json.dumps({"error": f"Invalid arguments for {call['name']}: {exc}"})


def run_tool_call(call: dict, allowed_tools: dict[str, BaseTool], customer_id: int) -> ToolMessage:
    """Run one tool call from the model, only if the tool is in allowed_tools.

    A model can name any tool, including one it was never given. Checking the
    name here, in code, is what keeps each agent limited to its own tools.

    customer_id is the logged-in customer. It is added after the model's arguments,
    so it replaces any customer_id the model wrote into the call.
    """
    tool = allowed_tools.get(call["name"])
    if tool is None:
        content = _not_available(call)
    else:
        try:
            content = tool.invoke({**call["args"], "customer_id": customer_id})
        except Exception as exc:  # noqa: BLE001  any bad-argument error goes back to the model
            content = _invalid_arguments(call, exc)
    return ToolMessage(content=content, tool_call_id=call["id"], name=call["name"])


async def arun_tool_call(
    call: dict, allowed_tools: dict[str, BaseTool], customer_id: int
) -> ToolMessage:
    """run_tool_call for the async graphs, whose tools may be calls to the MCP server.

    An unreachable MCP server fails the whole request instead of being reported to
    the model, which could only apologise or retry.
    """
    tool = allowed_tools.get(call["name"])
    if tool is None:
        content = _not_available(call)
    else:
        try:
            content = await tool.ainvoke({**call["args"], "customer_id": customer_id})
        except ToolServerError:
            raise
        except Exception as exc:  # noqa: BLE001  any bad-argument error goes back to the model
            content = _invalid_arguments(call, exc)
    return ToolMessage(content=content, tool_call_id=call["id"], name=call["name"])


def run_agent(message: str, customer_id: int) -> list[BaseMessage]:
    """Run the agent on one message from the logged-in customer and return the full message history."""
    # bind_tools sends every tool's name, argument schema and docstring with each request.
    llm = get_chat_model().bind_tools(TOOLS)
    allowed = {t.name: t for t in TOOLS}
    messages: list[BaseMessage] = [SystemMessage(single_agent_prompt()), HumanMessage(message)]

    for _ in range(MAX_LLM_CALLS):
        ai_message: AIMessage = llm.invoke(messages)
        # The model needs its own tool request in the history to make sense of the results after it.
        messages.append(ai_message)

        if not ai_message.tool_calls:  # no tool requested: this is the final answer
            return messages

        for call in ai_message.tool_calls:
            messages.append(run_tool_call(call, allowed, customer_id))

    raise AgentStepLimitError(f"No final answer after {MAX_LLM_CALLS} model calls")
