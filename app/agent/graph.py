"""The tool-calling agent from loop.py, expressed as a LangGraph graph.

    START -> model -> (tool_calls?) -> tools -> model -> ... -> (no tool_calls) -> END

Each step of the for loop becomes a node, the "if not ai_message.tool_calls"
check becomes a conditional edge, and the messages list becomes graph state.
build_agent_graph() takes the tools and prompt as arguments, so the same
function builds the single agent here and each specialist in multi.py.

The state also carries customer_id, set by code from the login token. No node
returns it, so the model cannot change it; call_tools hands it to every tool.
"""

import time
from collections.abc import Callable

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agent.loop import MAX_LLM_CALLS, AgentStepLimitError, run_tool_call
from app.agent.memory import recent_history
from app.agent.prompts import single_agent_prompt
from app.agent.tools import TOOLS
from app.agent.trace import trace
from app.llm import get_chat_model


class AgentState(MessagesState):
    customer_id: int


def build_agent_graph(
    tools: list[BaseTool], prompt: Callable[[], str], name: str = "agent"
) -> CompiledStateGraph:
    """name labels this agent's lines in the trace output."""
    llm = get_chat_model().bind_tools(tools)
    allowed = {t.name: t for t in tools}

    def call_model(state: AgentState) -> dict:
        # The system prompt is added on each call instead of being stored in state, so
        # several agents can share one conversation and each still sees only its own prompt.
        # Returning {"messages": [x]} appends x: MessagesState merges, it does not overwrite.
        started = time.perf_counter()
        ai_message = llm.invoke([SystemMessage(prompt()), *recent_history(state["messages"])])
        trace(f"{name}.model", ai_message, time.perf_counter() - started)
        return {"messages": [ai_message]}

    def call_tools(state: AgentState) -> dict:
        last = state["messages"][-1]
        results = [run_tool_call(call, allowed, state["customer_id"]) for call in last.tool_calls]
        for result in results:
            trace(f"{name}.tools", result)
        return {"messages": results}

    def route_after_model(state: AgentState) -> str:
        return "tools" if state["messages"][-1].tool_calls else END

    graph = StateGraph(AgentState)
    graph.add_node("model", call_model)
    graph.add_node("tools", call_tools)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", route_after_model, ["tools", END])
    graph.add_edge("tools", "model")
    return graph.compile()


AGENT_GRAPH = build_agent_graph(TOOLS, single_agent_prompt)


def run_graph_agent(message: str, customer_id: int) -> list[BaseMessage]:
    """Run the single graph agent on one message from the logged-in customer and return the
    full message history."""
    try:
        # One round is two graph steps (model, tools), so this allows MAX_LLM_CALLS model calls.
        result = AGENT_GRAPH.invoke(
            {"messages": [HumanMessage(message)], "customer_id": customer_id},
            config={"recursion_limit": 2 * MAX_LLM_CALLS},
        )
    except GraphRecursionError as exc:
        raise AgentStepLimitError(f"No final answer after {MAX_LLM_CALLS} model calls") from exc
    return result["messages"]
