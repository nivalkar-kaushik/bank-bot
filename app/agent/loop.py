"""A tool-calling agent written as a plain Python loop.

1. Send the conversation plus the tool schemas to the model.
2. If the reply contains tool_calls, run each tool, append the results as
   ToolMessages, and go back to step 1.
3. If the reply has no tool_calls, it is the final answer.
"""

import json

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from app.agent.prompts import single_agent_prompt
from app.agent.tools import TOOLS
from app.llm import get_chat_model

MAX_LLM_CALLS = 6  # stops a model that keeps calling tools from looping forever


class AgentStepLimitError(Exception):
    pass


def run_tool_call(call: dict, allowed_tools: dict[str, BaseTool]) -> ToolMessage:
    """Run one tool call from the model, only if the tool is in allowed_tools.

    A model can name any tool, including one it was never given. Checking the
    name here, in code, is what keeps each agent limited to its own tools.
    """
    tool = allowed_tools.get(call["name"])
    if tool is None:
        content = json.dumps({"error": f"Tool {call['name']} is not available"})
    else:
        try:
            content = tool.invoke(call["args"])
        except Exception as exc:  # bad arguments from the model: report back so it can retry
            content = json.dumps({"error": f"Invalid arguments for {call['name']}: {exc}"})
    return ToolMessage(content=content, tool_call_id=call["id"], name=call["name"])


def run_agent(message: str) -> list[BaseMessage]:
    """Run the agent on one customer message and return the full message history."""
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
            messages.append(run_tool_call(call, allowed))

    raise AgentStepLimitError(f"No final answer after {MAX_LLM_CALLS} model calls")
