"""Bank service functions exposed to the LLM as tools.

The model never sees this code. It sees each tool's name, its argument types
and its docstring, turned into a JSON schema by @tool. Those three things are
all it has to decide which tool to call and with what arguments, so the
docstrings are written for the model.

Every tool also takes customer_id, marked InjectedToolArg. That argument is left
out of the schema the model sees, so the model cannot choose it; run_tool_call in
loop.py fills it in from the logged-in customer. The service functions then only
return data that customer owns.

Each tool opens its own database session and returns JSON text, because a tool
result goes back to the model as a message.
"""

import json
from datetime import date
from typing import Annotated

from langchain_core.tools import BaseTool, InjectedToolArg, tool
from pydantic import BaseModel, Field

from app.db import SessionLocal
from app.models import RequestType
from app.services import accounts, service_requests, transactions
from app.services.errors import InvalidInputError, NotFoundError

# Set by code from the login token, hidden from the model.
LoggedInCustomer = Annotated[int, InjectedToolArg]


def _to_json(result: BaseModel | list[BaseModel]) -> str:
    if isinstance(result, list):
        return json.dumps([item.model_dump(mode="json") for item in result])
    return result.model_dump_json()


def _error(exc: Exception) -> str:
    # Returned instead of raised, so the model reads the problem and can tell the customer.
    return json.dumps({"error": str(exc)})


@tool
def list_my_accounts(customer_id: LoggedInCustomer) -> str:
    """List all bank accounts of the customer you are talking to, with account number,
    type (savings or current) and balance. Call this first when you need an account
    number the customer has not given you."""
    try:
        with SessionLocal() as db:
            return _to_json(accounts.list_accounts(db, customer_id))
    except NotFoundError as exc:
        return _error(exc)


@tool
def get_account_balance(account_number: str, customer_id: LoggedInCustomer) -> str:
    """Get the current balance of one account. Account numbers look like ACC1011."""
    try:
        with SessionLocal() as db:
            return _to_json(accounts.get_balance(db, customer_id, account_number))
    except NotFoundError as exc:
        return _error(exc)


@tool
def get_recent_transactions(
    account_number: str,
    customer_id: LoggedInCustomer,
    limit: Annotated[int, Field(ge=1, le=50)] = 5,
) -> str:
    """Get the most recent transactions on an account, newest first."""
    try:
        with SessionLocal() as db:
            return _to_json(
                transactions.list_recent_transactions(db, customer_id, account_number, limit)
            )
    except NotFoundError as exc:
        return _error(exc)


@tool
def get_transaction_details(
    account_number: str, transaction_id: int, customer_id: LoggedInCustomer
) -> str:
    """Get one transaction by its id on the given account."""
    try:
        with SessionLocal() as db:
            return _to_json(
                transactions.get_transaction(db, customer_id, account_number, transaction_id)
            )
    except NotFoundError as exc:
        return _error(exc)


@tool
def get_account_statement(
    account_number: str, from_date: date, to_date: date, customer_id: LoggedInCustomer
) -> str:
    """Get an account statement between two dates (inclusive, YYYY-MM-DD) with opening and
    closing balances. Use this for questions about a period, such as "last month"."""
    try:
        with SessionLocal() as db:
            return _to_json(
                transactions.get_statement(db, customer_id, account_number, from_date, to_date)
            )
    except (NotFoundError, InvalidInputError) as exc:
        return _error(exc)


@tool
def raise_service_request(
    request_type: RequestType,
    details: Annotated[str, Field(min_length=1, max_length=500)],
    customer_id: LoggedInCustomer,
) -> str:
    """Raise a service request for the customer: address_change (put the new address in
    details), cheque_book, or kyc_update. Only call this when the customer asks for it."""
    try:
        with SessionLocal() as db:
            return _to_json(
                service_requests.create_service_request(db, customer_id, request_type, details)
            )
    except NotFoundError as exc:
        return _error(exc)


@tool
def list_service_requests(customer_id: LoggedInCustomer) -> str:
    """List the customer's service requests and their status, newest first."""
    try:
        with SessionLocal() as db:
            return _to_json(service_requests.list_service_requests(db, customer_id))
    except NotFoundError as exc:
        return _error(exc)


TOOLS: list[BaseTool] = [
    list_my_accounts,
    get_account_balance,
    get_recent_transactions,
    get_transaction_details,
    get_account_statement,
    raise_service_request,
    list_service_requests,
]

# Tool sets for the specialist agents. list_my_accounts appears twice because the
# transactions agent also needs it to find an account number.
ACCOUNT_TOOLS: list[BaseTool] = [list_my_accounts, get_account_balance]
TRANSACTION_TOOLS: list[BaseTool] = [
    list_my_accounts,
    get_recent_transactions,
    get_transaction_details,
    get_account_statement,
]
SERVICE_TOOLS: list[BaseTool] = [raise_service_request, list_service_requests]

# Tools that change data. The agent graphs ask the customer to confirm before running one.
WRITE_TOOL_NAMES: frozenset[str] = frozenset({"raise_service_request"})


def describe_write(call: dict) -> str:
    """One line for the customer describing a write call, built from its arguments by code.

    The text shown for confirmation never comes from the model's own wording.
    """
    args = call.get("args", {})
    if call["name"] == "raise_service_request":
        request_type = str(getattr(args.get("request_type"), "value", args.get("request_type", "service")))
        return f"Raise a {request_type.replace('_', ' ')} request: {args.get('details', '')}"
    return f"Run {call['name'].replace('_', ' ')}"


def describe_write_result(content: str) -> str:
    """One line for the customer stating what a confirmed or declined write did, built from
    the tool result by code so the reply cannot claim a write that did not happen.

    Error details stay with the model and the logs; the customer gets a fixed sentence.
    """
    try:
        data = json.loads(content)
    except (TypeError, ValueError):
        data = None
    if not isinstance(data, dict):
        data = {}
    if data.get("status") == "declined":
        return "Cancelled. Nothing was saved."
    if "id" in data:
        request_type = str(data.get("request_type", "service")).replace("_", " ")
        return f"Request #{data['id']} raised ({request_type}), status: {data.get('status', 'open')}."
    return "The request was not raised because of an error. Nothing was saved."
