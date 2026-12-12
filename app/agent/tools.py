"""Bank service functions exposed to the LLM as tools.

The model never sees this code. It sees each tool's name, its argument types
and its docstring, turned into a JSON schema by @tool. Those three things are
all it has to decide which tool to call and with what arguments, so the
docstrings are written for the model.

Each tool opens its own database session and returns JSON text, because a tool
result goes back to the model as a message.
"""

import json
from datetime import date
from typing import Annotated

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from app.db import SessionLocal
from app.models import RequestType
from app.services import accounts, service_requests, transactions
from app.services.errors import InvalidInputError, NotFoundError


def _to_json(result: BaseModel | list[BaseModel]) -> str:
    if isinstance(result, list):
        return json.dumps([item.model_dump(mode="json") for item in result])
    return result.model_dump_json()


def _error(exc: Exception) -> str:
    # Returned instead of raised, so the model reads the problem and can tell the customer.
    return json.dumps({"error": str(exc)})


@tool
def list_customer_accounts(customer_id: int) -> str:
    """List all bank accounts held by a customer, with account number, type (savings or
    current) and balance. Call this first when you need an account number you do not have."""
    try:
        with SessionLocal() as db:
            return _to_json(accounts.list_accounts(db, customer_id))
    except NotFoundError as exc:
        return _error(exc)


@tool
def get_account_balance(account_number: str) -> str:
    """Get the current balance of one account. Account numbers look like ACC1011."""
    try:
        with SessionLocal() as db:
            return _to_json(accounts.get_balance(db, account_number))
    except NotFoundError as exc:
        return _error(exc)


@tool
def get_recent_transactions(
    account_number: str,
    limit: Annotated[int, Field(ge=1, le=50)] = 5,
) -> str:
    """Get the most recent transactions on an account, newest first."""
    try:
        with SessionLocal() as db:
            return _to_json(transactions.list_recent_transactions(db, account_number, limit))
    except NotFoundError as exc:
        return _error(exc)


@tool
def get_transaction_details(account_number: str, transaction_id: int) -> str:
    """Get one transaction by its id on the given account."""
    try:
        with SessionLocal() as db:
            return _to_json(transactions.get_transaction(db, account_number, transaction_id))
    except NotFoundError as exc:
        return _error(exc)


@tool
def get_account_statement(account_number: str, from_date: date, to_date: date) -> str:
    """Get an account statement between two dates (inclusive, YYYY-MM-DD) with opening and
    closing balances. Use this for questions about a period, such as "last month"."""
    try:
        with SessionLocal() as db:
            return _to_json(transactions.get_statement(db, account_number, from_date, to_date))
    except (NotFoundError, InvalidInputError) as exc:
        return _error(exc)


@tool
def raise_service_request(
    customer_id: int,
    request_type: RequestType,
    details: Annotated[str, Field(min_length=1, max_length=500)],
) -> str:
    """Raise a service request for a customer: address_change (put the new address in
    details), cheque_book, or kyc_update. Only call this when the customer asks for it."""
    try:
        with SessionLocal() as db:
            return _to_json(
                service_requests.create_service_request(db, customer_id, request_type, details)
            )
    except NotFoundError as exc:
        return _error(exc)


@tool
def list_service_requests(customer_id: int) -> str:
    """List a customer's service requests and their status, newest first."""
    try:
        with SessionLocal() as db:
            return _to_json(service_requests.list_service_requests(db, customer_id))
    except NotFoundError as exc:
        return _error(exc)


TOOLS: list[BaseTool] = [
    list_customer_accounts,
    get_account_balance,
    get_recent_transactions,
    get_transaction_details,
    get_account_statement,
    raise_service_request,
    list_service_requests,
]

# Tool sets for the specialist agents. list_customer_accounts appears twice because
# the transactions agent needs it to turn a customer id into an account number.
ACCOUNT_TOOLS: list[BaseTool] = [list_customer_accounts, get_account_balance]
TRANSACTION_TOOLS: list[BaseTool] = [
    list_customer_accounts,
    get_recent_transactions,
    get_transaction_details,
    get_account_statement,
]
SERVICE_TOOLS: list[BaseTool] = [raise_service_request, list_service_requests]
