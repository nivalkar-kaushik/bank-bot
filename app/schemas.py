"""Shapes of data going in and out of the service layer.

Services return these models instead of database rows, so the same output can
be sent as an HTTP response or handed to an LLM as a tool result.
"""

from datetime import date, datetime
from decimal import Decimal
from typing import Literal, Self
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from app.models import AccountType, RequestStatus, RequestType, TxnType


def paise_to_rupees(paise: int) -> Decimal:
    return (Decimal(paise) / 100).quantize(Decimal("0.01"))


class AccountOut(BaseModel):
    account_number: str
    account_type: AccountType
    balance: Decimal
    opened_on: date


class BalanceOut(BaseModel):
    account_number: str
    balance: Decimal
    currency: str = "INR"
    as_of: datetime


class TransactionOut(BaseModel):
    id: int
    posted_at: datetime
    txn_type: TxnType
    amount: Decimal
    description: str
    balance_after: Decimal


class StatementOut(BaseModel):
    account_number: str
    from_date: date
    to_date: date
    opening_balance: Decimal
    closing_balance: Decimal
    transactions: list[TransactionOut]


class ServiceRequestCreate(BaseModel):
    request_type: RequestType
    details: str = Field(min_length=1, max_length=500)


class ServiceRequestOut(BaseModel):
    id: int
    request_type: RequestType
    status: RequestStatus
    details: str
    created_at: datetime


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int  # seconds


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


class ConversationRequest(BaseModel):
    """A new message, or the answer to a confirmation the thread is waiting for."""

    message: str | None = Field(default=None, min_length=1, max_length=2000)
    thread_id: UUID | None = Field(
        default=None,
        description="Conversation to continue. Omit to start a new one; the response returns its id.",
    )
    confirm: bool | None = Field(
        default=None,
        description="Answer to a pending confirmation in this thread: true runs the action, false cancels it.",
    )

    @model_validator(mode="after")
    def _message_or_confirm(self) -> Self:
        if (self.message is None) == (self.confirm is None):
            raise ValueError("Send exactly one of message and confirm")
        if self.confirm is not None and self.thread_id is None:
            raise ValueError("confirm needs the thread_id of the conversation that is waiting")
        return self


class ToolCallRecord(BaseModel):
    name: str
    args: dict


class PendingAction(BaseModel):
    tool: str
    args: dict
    summary: str  # customer-facing line built by code from the arguments


class ChatResponse(BaseModel):
    reply: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    llm_calls: int = 1
    tool_calls: list[ToolCallRecord] = []
    route: str | None = None  # specialist chosen by the coordinator, multi-agent only
    thread_id: str | None = None  # conversation id, multi-agent only
    status: Literal["answered", "awaiting_confirmation"] = "answered"
    pending_actions: list[PendingAction] = []  # writes waiting for confirm true or false


class SessionMessage(BaseModel):
    type: str  # human, ai or tool
    content: str
    tool_calls: list[ToolCallRecord] = []
    tool_name: str | None = None


class SessionOut(BaseModel):
    thread_id: str
    route: str | None
    messages: list[SessionMessage]
    pending_actions: list[PendingAction] = []
