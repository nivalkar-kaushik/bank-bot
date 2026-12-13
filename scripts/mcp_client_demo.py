"""Talk to the BankBot MCP server the way any MCP client would, with no LLM involved.

Needs both servers running:
    uv run fastapi dev app/main.py      # REST API on :8000, issues the login token
    uv run python -m mcp_server         # MCP server on :8001

Then:
    uv run python -m scripts.mcp_client_demo [email] [other-customer's-account]

Steps:
1. Log in through the REST API to get a JWT.
2. Connect to the MCP server with that JWT as a Bearer token.
3. tools/list: what an LLM client would hand to its model.
4. tools/call on the customer's own accounts.
5. tools/call on another customer's account: refused inside the result.
6. Connect with no token: refused with HTTP 401 before any tool runs.

The demo password comes from BANKBOT_DEMO_PASSWORD (see .env), never from the command line.
"""

import asyncio
import json
import os
import sys

import httpx
import httpx2
from mcp import Client, MCPError
from mcp.client.streamable_http import streamable_http_client

API_URL = os.getenv("BANKBOT_API_URL", "http://127.0.0.1:8000")
MCP_URL = os.getenv(
    "BANKBOT_MCP_URL",
    f"http://{os.getenv('BANKBOT_MCP_HOST', '127.0.0.1')}:{os.getenv('BANKBOT_MCP_PORT', '8001')}/mcp",
)


def login(email: str) -> str:
    password = os.getenv("BANKBOT_DEMO_PASSWORD")
    if not password:
        sys.exit("Set BANKBOT_DEMO_PASSWORD first: set -a; source .env; set +a")
    response = httpx.post(
        f"{API_URL}/auth/token", data={"username": email, "password": password}, timeout=10
    )
    if response.status_code != 200:
        sys.exit(f"Login failed: HTTP {response.status_code} {response.text}")
    return response.json()["access_token"]


def connect(token: str | None) -> Client:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    http = httpx2.AsyncClient(headers=headers, timeout=httpx2.Timeout(30, read=300))
    return Client(streamable_http_client(MCP_URL, http_client=http))


def show(title: str, result) -> None:
    status = "ERROR" if result.is_error else "ok"
    print(f"\n--- {title}  [{status}]")
    if result.structured_content is not None:
        print(json.dumps(result.structured_content, indent=2))
    else:
        for block in result.content:
            print(getattr(block, "text", block))


async def main(email: str, other_account: str) -> None:
    token = login(email)
    print(f"Logged in as {email}; token starts {token[:12]}...")

    async with connect(token) as client:
        info = client.server_info
        print(f"Connected to MCP server: {info.name if info else 'unknown'}")

        print("\n=== tools/list (what an LLM client gives its model) ===")
        for tool in (await client.list_tools()).tools:
            args = ", ".join(tool.input_schema.get("properties", {})) or "no arguments"
            kind = "read" if tool.annotations and tool.annotations.read_only_hint else "WRITE"
            print(f"- {tool.name}({args})  [{kind}]")
            print(f"    {' '.join(tool.description.split())}")

        print("\n=== tools/call ===")
        mine = await client.call_tool("list_my_accounts", {})
        show("list_my_accounts {}", mine)

        accounts = mine.structured_content
        rows = accounts.get("result", accounts) if isinstance(accounts, dict) else accounts
        if rows:
            own = rows[0]["account_number"]
            show(
                f"get_account_balance {{'account_number': '{own}'}}",
                await client.call_tool("get_account_balance", {"account_number": own}),
            )

        show(
            f"get_account_balance {{'account_number': '{other_account}'}}  (not this customer's)",
            await client.call_tool("get_account_balance", {"account_number": other_account}),
        )

    print("\n=== connect with no token ===")
    try:
        async with connect(None) as client:
            await client.list_tools()
        print("Unexpected: connected without a token")
    except (MCPError, httpx2.HTTPError, ExceptionGroup) as exc:
        # The transport runs in a task group, so the HTTP error can arrive inside an ExceptionGroup.
        while isinstance(exc, ExceptionGroup) and exc.exceptions:
            exc = exc.exceptions[0]
        print(f"Refused: {type(exc).__name__}: {exc}")
        print("(The server answered HTTP 401 before any MCP method ran.)")


if __name__ == "__main__":
    asyncio.run(
        main(
            sys.argv[1] if len(sys.argv) > 1 else "asha@example.com",
            sys.argv[2] if len(sys.argv) > 2 else "ACC1031",
        )
    )
