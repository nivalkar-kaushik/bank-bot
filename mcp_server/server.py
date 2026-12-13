"""BankBot MCP server: the bank tools over the Model Context Protocol.

Any MCP client can connect, list the tools (tools/list) and call them (tools/call).
The tools call the same service functions as the REST API and the in-process agent
tools in app/agent/tools.py, so the bank logic lives in one place: app/services.

Who is calling: the client sends the customer's login JWT in the Authorization
header, the same token that POST /auth/token issues. JwtVerifier checks it on every
HTTP request, before any tool runs, and a request without a valid token gets 401.
Each tool then reads the customer id from the verified token. No tool takes a
customer_id argument, so neither the client nor the model behind it can pick whose
data to read.

The tool descriptions are taken from app/agent/tools.py, so the model sees the same
text over MCP as it does in-process.
"""

import logging
import os
from datetime import date

import jwt
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations

from app.agent import tools as agent_tools
from app.auth import decode_token
from app.db import SessionLocal
from app.models import RequestType
from app.redaction import RedactingFilter
from app.schemas import (
    AccountOut,
    BalanceOut,
    ServiceRequestOut,
    StatementOut,
    TransactionOut,
)
from app.services import accounts, service_requests, transactions
from app.services.errors import InvalidInputError, NotFoundError

HOST = os.getenv("BANKBOT_MCP_HOST", "127.0.0.1")
PORT = int(os.getenv("BANKBOT_MCP_PORT", "8001"))
# The REST API that issues the tokens this server accepts.
API_URL = os.getenv("BANKBOT_API_URL", "http://127.0.0.1:8000")

# Hints a client can use to decide what to show or confirm. They are not enforced.
READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)
WRITES = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)


class JwtVerifier:
    """Checks the BankBot login JWT that the client sends as a Bearer token."""

    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            customer_id, expires_at = decode_token(token)
        except (jwt.InvalidTokenError, ValueError):
            return None  # the SDK answers 401 for us
        return AccessToken(
            token=token,
            client_id="bankbot",
            scopes=[],
            expires_at=expires_at,
            subject=str(customer_id),
        )


mcp = MCPServer(
    name="bankbot",
    instructions="Banking tools for the logged-in customer. Every tool acts on the account "
    "holder identified by the Bearer token; no tool accepts a customer id.",
    token_verifier=JwtVerifier(),
    auth=AuthSettings(
        issuer_url=API_URL,
        resource_server_url=f"http://{HOST}:{PORT}/mcp",
        # Our JWTs carry no audience claim, so there is nothing for the SDK to compare.
        validate_token_resource=False,
    ),
)

# The SDK logs a failed tool's error text, such as "Account ACC1031 not found". It sets
# up its handlers on the root logger in MCPServer(), so the filter goes on them here.
for handler in logging.getLogger().handlers:
    handler.addFilter(RedactingFilter())


def _customer_id() -> int:
    """The customer the verified Bearer token belongs to."""
    token = get_access_token()
    if token is None or token.subject is None:
        # Unreachable while auth is configured: unauthenticated requests stop at 401.
        raise ToolError("Not authenticated")
    return int(token.subject)


@mcp.tool(description=agent_tools.list_my_accounts.description, annotations=READ_ONLY)
def list_my_accounts() -> list[AccountOut]:
    try:
        with SessionLocal() as db:
            return accounts.list_accounts(db, _customer_id())
    except NotFoundError as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool(description=agent_tools.get_account_balance.description, annotations=READ_ONLY)
def get_account_balance(account_number: str) -> BalanceOut:
    try:
        with SessionLocal() as db:
            return accounts.get_balance(db, _customer_id(), account_number)
    except NotFoundError as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool(description=agent_tools.get_recent_transactions.description, annotations=READ_ONLY)
def get_recent_transactions(account_number: str, limit: int = 5) -> list[TransactionOut]:
    if not 1 <= limit <= 50:
        raise ToolError("limit must be between 1 and 50")
    try:
        with SessionLocal() as db:
            return transactions.list_recent_transactions(db, _customer_id(), account_number, limit)
    except NotFoundError as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool(description=agent_tools.get_transaction_details.description, annotations=READ_ONLY)
def get_transaction_details(account_number: str, transaction_id: int) -> TransactionOut:
    try:
        with SessionLocal() as db:
            return transactions.get_transaction(db, _customer_id(), account_number, transaction_id)
    except NotFoundError as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool(description=agent_tools.get_account_statement.description, annotations=READ_ONLY)
def get_account_statement(account_number: str, from_date: str, to_date: str) -> StatementOut:

    try:
        start, end = date.fromisoformat(from_date), date.fromisoformat(to_date)
    except ValueError as exc:
        raise ToolError("Dates must be YYYY-MM-DD") from exc
    try:
        with SessionLocal() as db:
            return transactions.get_statement(db, _customer_id(), account_number, start, end)
    except (NotFoundError, InvalidInputError) as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool(description=agent_tools.raise_service_request.description, annotations=WRITES)
def raise_service_request(request_type: RequestType, details: str) -> ServiceRequestOut:
    if not 1 <= len(details) <= 500:
        raise ToolError("details must be 1 to 500 characters")
    try:
        with SessionLocal() as db:
            return service_requests.create_service_request(
                db, _customer_id(), request_type, details
            )
    except NotFoundError as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool(description=agent_tools.list_service_requests.description, annotations=READ_ONLY)
def list_service_requests() -> list[ServiceRequestOut]:
    try:
        with SessionLocal() as db:
            return service_requests.list_service_requests(db, _customer_id())
    except NotFoundError as exc:
        raise ToolError(str(exc)) from exc
