"""Read and delete stored conversations of the multi-agent endpoint.

A conversation can only be read or deleted by the customer who started it. Any other
caller gets 404, the same as for a thread_id that does not exist.
"""

from uuid import UUID

from fastapi import APIRouter, Response, status
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from app.agent.multi import delete_session, get_session
from app.auth import CurrentCustomer
from app.schemas import PendingAction, SessionMessage, SessionOut, ToolCallRecord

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
async def read_session(thread_id: UUID, customer_id: CurrentCustomer) -> SessionOut:
    """Everything stored for one conversation: every message, including tool calls and results,
    and any write action waiting for confirmation."""
    values = await get_session(str(thread_id), customer_id)  # NotFoundError becomes 404 in main.py
    return SessionOut(
        thread_id=str(thread_id),
        route=values.get("route"),
        messages=[_to_session_message(m) for m in values.get("messages", [])],
        pending_actions=[PendingAction(**a) for a in values["pending_actions"]],
    )


@router.delete("/{thread_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_session(thread_id: UUID, customer_id: CurrentCustomer) -> Response:
    """Delete a conversation and all its checkpoints."""
    await delete_session(str(thread_id), customer_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
