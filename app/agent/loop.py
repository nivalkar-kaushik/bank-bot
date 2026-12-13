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
from pydantic import ValidationError

from app.agent.mcp_client import ToolServerError
from app.agent.prompts import single_agent_prompt
from app.agent.tools import TOOLS, WRITE_TOOL_NAMES
from app.llm import get_chat_model

MAX_LLM_CALLS = 6  # stops a model that keeps calling tools from looping forever


class AgentStepLimitError(Exception):
    pass


def _not_available(call: dict) -> str:
    return json.dumps({"error": f"Tool {call['name']} is not available"})


def _invalid_arguments(call: dict, exc: Exception | str) -> str:
    return json.dumps({"error": f"Invalid arguments for {call['name']}: {exc}"})


def _needs_confirmation() -> str:
    return json.dumps(
        {"error": "This action needs the customer's confirmation, which this chat does not offer. Nothing was done."}
    )


_TOOL_DEFINITIONS: dict[str, BaseTool] = {t.name: t for t in TOOLS}


def argument_error(call: dict) -> str | None:
    """Why the model's arguments do not fit the tool, or None when they fit.

    The check uses the in-process tool definition, which the MCP server's tools copy, so
    it gives the same answer for both tool sources. customer_id is not part of the
    schema the model sees, so a customer_id in the arguments is ignored here.
    """
    tool = _TOOL_DEFINITIONS.get(call["name"])
    if tool is None:
        return None
    try:
        tool.tool_call_schema.model_validate(call["args"])
    except ValidationError as exc:
        return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in exc.errors())
    return None


def invalid_arguments_message(call: dict, error: str) -> ToolMessage:
    """The tool result for a call whose arguments do not fit the tool. The tool is not run."""
    return ToolMessage(content=_invalid_arguments(call, error), tool_call_id=call["id"], name=call["name"])


def declined_message(call: dict) -> ToolMessage:
    """The tool result for a write call the customer declined. The tool is not run."""
    content = json.dumps({"status": "declined", "detail": "The customer declined. Nothing was done."})
    return ToolMessage(content=content, tool_call_id=call["id"], name=call["name"])


def run_tool_call(
    call: dict, allowed_tools: dict[str, BaseTool], customer_id: int, *, allow_writes: bool = False
) -> ToolMessage:
    """Run one tool call from the model, only if the tool is in allowed_tools.

    A model can name any tool, including one it was never given. Checking the
    name here, in code, is what keeps each agent limited to its own tools.

    customer_id is the logged-in customer. It is added after the model's arguments,
    so it replaces any customer_id the model wrote into the call.

    A write tool (WRITE_TOOL_NAMES) runs only when allow_writes is True, which the
    caller sets after the customer has confirmed. By default it is refused, and the
    refusal goes back to the model as the tool result.
    """
    tool = allowed_tools.get(call["name"])
    if tool is None:
        content = _not_available(call)
    elif call["name"] in WRITE_TOOL_NAMES and not allow_writes:
        content = _needs_confirmation()
    else:
        try:
            content = tool.invoke({**call["args"], "customer_id": customer_id})
        except Exception as exc:  # noqa: BLE001  any bad-argument error goes back to the model
            content = _invalid_arguments(call, exc)
    return ToolMessage(content=content, tool_call_id=call["id"], name=call["name"])


async def arun_tool_call(
    call: dict, allowed_tools: dict[str, BaseTool], customer_id: int, *, allow_writes: bool = False
) -> ToolMessage:
    """run_tool_call for the async graphs, whose tools may be calls to the MCP server.

    An unreachable MCP server fails the whole request instead of being reported to
    the model, which could only apologise or retry. Write tools are refused unless
    allow_writes is True, as in run_tool_call.
    """
    tool = allowed_tools.get(call["name"])
    if tool is None:
        content = _not_available(call)
    elif call["name"] in WRITE_TOOL_NAMES and not allow_writes:
        content = _needs_confirmation()
    else:
        try:
            content = await tool.ainvoke({**call["args"], "customer_id": customer_id})
        except ToolServerError:
            raise
        except Exception as exc:  # noqa: BLE001  any bad-argument error goes back to the model
            content = _invalid_arguments(call, exc)
    return ToolMessage(content=content, tool_call_id=call["id"], name=call["name"])


def run_agent(message: str, customer_id: int) -> list[BaseMessage]:
    """Run the agent on one message from the logged-in customer and return the full message history.

    This loop keeps no saved state to pause in, so it cannot ask the customer to confirm:
    write tools are refused and the model is told nothing was done.
    """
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
