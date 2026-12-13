from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated
from uuid import uuid4

import httpx
from fastapi import APIRouter, Depends, HTTPException, status
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.agent.graph import run_graph_agent
from app.agent.loop import AgentStepLimitError, run_agent
from app.agent.mcp_client import ToolServerError, open_toolbox
from app.agent.multi import run_multi_agent
from app.auth import CurrentCustomer, current_customer_id, oauth2_scheme
from app.llm import OLLAMA_MODEL, get_chat_model
from app.schemas import ChatRequest, ChatResponse, ConversationRequest, ToolCallRecord

SYSTEM_PROMPT = (
    "You are BankBot, the customer support assistant for Example Bank in India. "
    "Answer customer questions about their accounts, transactions and service requests "
    "clearly and briefly. Amounts are in Indian rupees."
)

# Every chat endpoint needs a valid token, including /chat, which reads no account data:
# routes are closed by default and opened only on purpose.
router = APIRouter(tags=["chat"], dependencies=[Depends(current_customer_id)])

# The caller's raw token. With BANKBOT_TOOLS=mcp it is forwarded to the MCP server, which
# checks it again and reads the customer from it.
BearerToken = Annotated[str, Depends(oauth2_scheme)]


@contextmanager
def llm_errors_as_http() -> Iterator[None]:
    """Turn LLM and agent failures into HTTP errors the caller can act on."""
    try:
        yield
    except httpx.TransportError as exc:  # connection refused or timed out
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "LLM server is not reachable") from exc
    except AgentStepLimitError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc
    except ToolServerError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Tool server is not reachable") from exc


def ask(message: str) -> ChatResponse:
    """Send one customer message to the LLM. No tools, no memory of earlier messages."""
    llm = get_chat_model()

    # The system message carries instructions the customer never sees; it goes first.
    messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(message)]
    ai_message = llm.invoke(messages)

    usage = ai_message.usage_metadata or {}  # None when the provider reports no token counts
    return ChatResponse(
        reply=ai_message.content,
        model=llm.model,
        input_tokens=usage.get("input_tokens"),
        output_tokens=usage.get("output_tokens"),
    )


def summarise_run(
    messages: list[BaseMessage], route: str | None = None, thread_id: str | None = None
) -> ChatResponse:
    """Build the API response from an agent run: final reply plus totals across the model calls
    stored in the message history. The coordinator's routing call is not stored there, so it is
    not counted."""
    ai_messages = [m for m in messages if isinstance(m, AIMessage)]
    usages = [m.usage_metadata or {} for m in ai_messages]
    return ChatResponse(
        reply=ai_messages[-1].content,
        model=OLLAMA_MODEL,
        input_tokens=sum(u.get("input_tokens", 0) for u in usages),
        output_tokens=sum(u.get("output_tokens", 0) for u in usages),
        llm_calls=len(ai_messages),
        tool_calls=[
            ToolCallRecord(name=c["name"], args=c["args"]) for m in ai_messages for c in m.tool_calls
        ],
        route=route,
        thread_id=thread_id,
    )


@router.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest) -> ChatResponse:
    """LLM only: no tools, no memory."""
    with llm_errors_as_http():
        return ask(body.message)


@router.post("/agent", response_model=ChatResponse)
def agent_chat(body: ChatRequest, customer_id: CurrentCustomer) -> ChatResponse:
    """Single agent with all tools, as a plain Python loop (app/agent/loop.py)."""
    with llm_errors_as_http():
        messages = run_agent(body.message, customer_id)
    return summarise_run(messages)


@router.post("/agent/graph", response_model=ChatResponse)
async def agent_graph_chat(
    body: ChatRequest, customer_id: CurrentCustomer, token: BearerToken
) -> ChatResponse:
    """Single agent with all tools, as a LangGraph graph (app/agent/graph.py). Tools are
    in-process or on the MCP server, as BANKBOT_TOOLS sets."""
    with llm_errors_as_http():
        async with open_toolbox(token) as toolbox:
            messages = await run_graph_agent(body.message, customer_id, toolbox)
    return summarise_run(messages)


@router.post("/agent/multi", response_model=ChatResponse)
async def multi_agent_chat(
    body: ConversationRequest, customer_id: CurrentCustomer, token: BearerToken
) -> ChatResponse:
    """Coordinator routes to one specialist agent (app/agent/multi.py). Send the returned
    thread_id with the next message to continue the same conversation. A thread started
    by another customer returns 404. Tools are in-process or on the MCP server, as
    BANKBOT_TOOLS sets."""
    thread_id = str(body.thread_id or uuid4())
    with llm_errors_as_http():
        async with open_toolbox(token) as toolbox:
            messages, route = await run_multi_agent(body.message, thread_id, customer_id, toolbox)
    return summarise_run(messages, route, thread_id)
