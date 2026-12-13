"""Conversation memory: where history is stored, and how much of it each model call sees.

Storage: a LangGraph checkpointer saves the graph state after every node, keyed by
thread_id, in a SQLite file kept separate from the bank database. The graphs run
async, so the checkpointer is the async SQLite one. It holds an open connection, so
it is opened at app startup and closed at shutdown (open_checkpointer).

Window: stored history grows with every turn, but each model call receives only
the most recent messages that fit in HISTORY_TOKEN_BUDGET. Everything stays in
storage; only what is sent to the model is cut.
"""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

SESSIONS_DB_PATH = os.getenv("BANKBOT_SESSIONS_DB", "bankbot_sessions.db")
HISTORY_TOKEN_BUDGET = int(os.getenv("BANKBOT_HISTORY_TOKENS", "3000"))


@asynccontextmanager
async def open_checkpointer() -> AsyncIterator[AsyncSqliteSaver]:
    async with AsyncSqliteSaver.from_conn_string(SESSIONS_DB_PATH) as checkpointer:
        yield checkpointer


def recent_history(messages: list[BaseMessage]) -> list[BaseMessage]:
    """The most recent messages within HISTORY_TOKEN_BUDGET.

    The window always starts at a customer message, so a tool result is never
    sent without the tool call that produced it.
    """
    window = trim_messages(
        messages,
        max_tokens=HISTORY_TOKEN_BUDGET,
        token_counter=count_tokens_approximately,
        strategy="last",
        start_on="human",
    )
    if window:
        return window
    # The current turn alone is over budget: send all of it rather than drop the question.
    last_human = max(
        (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0
    )
    return messages[last_human:]


def conversation_only(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Customer messages and final replies, without tool calls and tool results."""
    return [
        m
        for m in messages
        if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and not m.tool_calls)
    ]
