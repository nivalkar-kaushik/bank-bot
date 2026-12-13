"""Coordinator plus specialist agents, with conversation memory.

    START -> coordinator -> accounts | transactions | service | general -> END

The coordinator makes one structured routing decision and has no tools. Each
specialist is the stage 3b agent graph with its own prompt and a subset of the
tools, added to this graph as a subgraph node. All of them share one messages list.

The graph is compiled with a checkpointer, so its state is saved after every node
under the request's thread_id and the next request on that thread starts from it.

The saved state includes customer_id, so each thread belongs to the customer who
started it. A thread that belongs to someone else is treated as if it did not exist.

The graph is async and its checkpointer holds an open database connection, so both
are created at app startup by bank_graph_lifespan() (entered in app/main.py).
"""

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal
from uuid import uuid4

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from app.agent import prompts
from app.agent.graph import AgentState, build_agent_graph
from app.agent.loop import MAX_LLM_CALLS, AgentStepLimitError
from app.agent.mcp_client import Toolbox, tool_source
from app.agent.memory import conversation_only, open_checkpointer, recent_history
from app.agent.tools import ACCOUNT_TOOLS, SERVICE_TOOLS, TRANSACTION_TOOLS
from app.agent.trace import trace
from app.llm import get_chat_model
from app.services.errors import NotFoundError

Specialist = Literal["accounts", "transactions", "service", "general"]
SPECIALIST_TOOLS: dict[str, list] = {
    "accounts": ACCOUNT_TOOLS,
    "transactions": TRANSACTION_TOOLS,
    "service": SERVICE_TOOLS,
    "general": [],
}
SPECIALISTS: list[str] = list(SPECIALIST_TOOLS)


class RouteDecision(BaseModel):
    """The coordinator's output. Ollama constrains the model to emit JSON matching this schema."""

    specialist: Specialist = Field(description="Specialist that handles the customer's latest message")


class BankState(AgentState):
    # customer_id comes from AgentState; specialist subgraphs read it from the shared state.
    route: Specialist | None


def build_bank_graph(checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
    router_llm = get_chat_model().with_structured_output(RouteDecision, include_raw=True)
    general_llm = get_chat_model()

    async def coordinator(state: BankState) -> dict:
        # The coordinator only needs what was said, not the tool traffic behind each answer.
        history = recent_history(conversation_only(state["messages"]))
        trace("coordinator", state["messages"][-1])
        trace("coordinator", f"sees {len(history)} of {len(state['messages'])} stored messages")
        started = time.perf_counter()
        result = await router_llm.ainvoke([SystemMessage(prompts.coordinator_prompt()), *history])
        trace("coordinator", result["raw"], time.perf_counter() - started)  # the JSON the model produced

        decision: RouteDecision | None = result["parsed"]
        if decision is None:
            # Output that does not match RouteDecision goes to the general agent instead of failing.
            # The error type only: the error text can quote the model's output.
            trace("coordinator", f"could not parse routing output: {type(result['parsing_error']).__name__}")
        route = decision.specialist if decision else "general"
        tool_names = ", ".join(t.name for t in SPECIALIST_TOOLS[route]) or "none"
        trace("coordinator", f"edge coordinator -> {route}  (tools: {tool_names})")
        return {"route": route}

    async def general(state: BankState) -> dict:
        history = recent_history(conversation_only(state["messages"]))
        started = time.perf_counter()
        reply = await general_llm.ainvoke([SystemMessage(prompts.general_prompt()), *history])
        trace("general.model", reply, time.perf_counter() - started)
        return {"messages": [reply]}

    graph = StateGraph(BankState)
    graph.add_node("coordinator", coordinator)
    graph.add_node("accounts", build_agent_graph(SPECIALIST_TOOLS["accounts"], prompts.accounts_prompt, "accounts"))
    graph.add_node(
        "transactions",
        build_agent_graph(SPECIALIST_TOOLS["transactions"], prompts.transactions_prompt, "transactions"),
    )
    graph.add_node("service", build_agent_graph(SPECIALIST_TOOLS["service"], prompts.service_prompt, "service"))
    graph.add_node("general", general)

    graph.add_edge(START, "coordinator")
    graph.add_conditional_edges("coordinator", lambda state: state["route"], SPECIALISTS)
    for name in SPECIALISTS:
        graph.add_edge(name, END)
    # Subgraphs inherit this checkpointer.
    return graph.compile(checkpointer=checkpointer)


_bank_graph: CompiledStateGraph | None = None
_checkpointer: BaseCheckpointSaver | None = None


@asynccontextmanager
async def bank_graph_lifespan() -> AsyncIterator[None]:
    """Open the conversation store and build the graph for the life of the app."""
    global _bank_graph, _checkpointer
    async with open_checkpointer() as checkpointer:
        _checkpointer, _bank_graph = checkpointer, build_bank_graph(checkpointer)
        try:
            yield
        finally:
            _bank_graph = _checkpointer = None


def _graph() -> CompiledStateGraph:
    if _bank_graph is None:
        raise RuntimeError("The bank graph is built at app startup; enter bank_graph_lifespan() first")
    return _bank_graph


def _thread_config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


async def _owned_state(thread_id: str, customer_id: int) -> dict[str, Any] | None:
    """The thread's saved state, None if it has none yet.

    Raises NotFoundError when the thread belongs to another customer, or was saved
    without an owner, so its contents are never read or extended by this caller.
    """
    values = (await _graph().aget_state(_thread_config(thread_id))).values
    if not values:
        return None
    if values.get("customer_id") != customer_id:
        raise NotFoundError("Session not found")
    return values


async def run_multi_agent(
    message: str, thread_id: str, customer_id: int, toolbox: Toolbox | None = None
) -> tuple[list[BaseMessage], str]:
    """Add one message from the logged-in customer to a conversation and route it to a specialist.

    Returns only this turn's messages (from the new customer message onward) and
    the route taken. Earlier turns stay in the checkpointer. toolbox defaults to the
    in-process tools.
    """
    stored = len((await _owned_state(thread_id, customer_id) or {}).get("messages", []))
    # The message itself is traced by the coordinator, where the trace mode controls its detail.
    trace("flow", f"START  thread={thread_id}  customer={customer_id}  "
          f"stored history: {stored} messages  tools: {tool_source(toolbox)}")

    # A fixed id lets this turn's messages be found in the returned history.
    human = HumanMessage(message, id=str(uuid4()))
    started = time.perf_counter()
    try:
        result = await _graph().ainvoke(
            {"messages": [human], "customer_id": customer_id},
            config={
                # The toolbox is passed per request and is not saved in the checkpoint.
                "configurable": {"thread_id": thread_id, "toolbox": toolbox},
                "recursion_limit": 2 * MAX_LLM_CALLS + 2,
            },
        )
    except GraphRecursionError as exc:
        raise AgentStepLimitError(f"No final answer after {MAX_LLM_CALLS} model calls") from exc

    messages = result["messages"]
    turn_start = next(i for i, m in enumerate(messages) if m.id == human.id)
    trace("flow", f"END  route={result['route']}  stored history: {len(messages)} messages",
          time.perf_counter() - started)
    return messages[turn_start:], result["route"]


async def get_session(thread_id: str, customer_id: int) -> dict[str, Any]:
    """The saved state of one of the customer's conversations."""
    values = await _owned_state(thread_id, customer_id)
    if values is None:
        raise NotFoundError("Session not found")
    return values


async def delete_session(thread_id: str, customer_id: int) -> None:
    """Remove every saved checkpoint of one of the customer's conversations."""
    await get_session(thread_id, customer_id)  # raises unless the caller owns the thread
    _graph()  # raises before startup, like every other entry point
    await _checkpointer.adelete_thread(thread_id)
