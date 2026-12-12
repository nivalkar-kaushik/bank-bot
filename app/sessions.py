"""Read and delete stored conversations of the multi-agent endpoint.

There is no authentication yet: anyone who knows a thread_id can read that
conversation, including the account data in it. thread_ids are random UUIDs, which
makes them hard to guess but not secret once shared.
"""

from uuid import UUID

from fastapi import APIRouter, HTTPException, Response, status
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from app.agent.multi import delete_session, get_session
from app.schemas import SessionMessage, SessionOut, ToolCallRecord

router = APIRouter(prefix="/sessions", tags=["sessions"])


def _to_session_message(m: BaseMessage) -> SessionMessage:
    return SessionMessage(
        type=m.type,
        content=str(m.content),
        tool_calls=[ToolCallRecord(name=c["name"], args=c["args"]) for c in m.tool_calls]
        if isinstance(m, AIMessage)
        else [],
        tool_name=m.name if isinstance(m, ToolMessage) else None,
    )


@router.get("/{thread_id}", response_model=SessionOut)
def read_session(thread_id: UUID) -> SessionOut:
    """Everything stored for one conversation: every message, including tool calls and results."""
    values = get_session(str(thread_id))
    if values is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Session not found")
    return SessionOut(
        thread_id=str(thread_id),
        route=values.get("route"),
        messages=[_to_session_message(m) for m in values.get("messages", [])],
    )


@router.delete("/{thread_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_session(thread_id: UUID) -> Response:
    """Delete a conversation and all its checkpoints."""
    delete_session(str(thread_id))
    return Response(status_code=status.HTTP_204_NO_CONTENT)
