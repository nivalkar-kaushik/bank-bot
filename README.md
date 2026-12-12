# BankBot

A learning project: a banking assistant built up in stages with FastAPI, SQLite, LangGraph and a local Ollama model. All customer data is synthetic.

## Run

```bash
uv sync                                         # install dependencies into .venv
export BANKBOT_JWT_SECRET=$(openssl rand -hex 32)   # token signing key, new per shell
export BANKBOT_DEMO_PASSWORD='<choose one>'     # password of every synthetic customer
uv run python -m scripts.seed                   # reset bankbot.db; prints each login email
uv run fastapi dev app/main.py                  # API on http://127.0.0.1:8000, docs at /docs
```

Every endpoint except `/health` and `/auth/token` needs a bearer token. In `/docs`, click **Authorize** and enter a customer's email as the username plus the demo password. A new `BANKBOT_JWT_SECRET` invalidates all issued tokens, so log in again after changing it.

Requires Ollama running locally with `qwen2.5:7b` pulled (`ollama pull qwen2.5:7b`).

| Variable | Default |
|----------|---------|
| `BANKBOT_JWT_SECRET` | none, required: at least 32 random characters. The server refuses to start without it |
| `BANKBOT_TOKEN_MINUTES` | `30` (token lifetime) |
| `BANKBOT_DEMO_PASSWORD` | none, required by `scripts/seed.py` only: at least 8 characters |
| `BANKBOT_DATABASE_URL` | `sqlite:///./bankbot.db` |
| `OLLAMA_MODEL` | `qwen2.5:7b` |
| `OLLAMA_BASE_URL` | `http://localhost:11434` |
| `OLLAMA_TIMEOUT_SECONDS` | `120` |
| `OLLAMA_NUM_CTX` | `8192` (tokens the model reads per call) |
| `BANKBOT_SESSIONS_DB` | `bankbot_sessions.db` (conversation checkpoints) |
| `BANKBOT_HISTORY_TOKENS` | `3000` (history sent to each model call) |
| `BANKBOT_TRACE` | `off`. Per-node console trace: `meta` (types, tool and argument names, lengths, timing; no message text), `redacted` (text with identifiers masked), `full` (raw text, synthetic data only) |

## Layout

| Path | Role |
|------|------|
| `app/models.py` | SQLAlchemy tables. Money is stored as integer paise. |
| `app/schemas.py` | Pydantic models returned by services and routes. |
| `app/auth.py` | Login (`POST /auth/token`), scrypt password hashes, JWT issue and check. `CurrentCustomer` gives a route the logged-in customer's id. |
| `app/services/` | Business logic. Account lookups take the customer id and return only that customer's accounts. Raises `NotFoundError` / `InvalidInputError`, never HTTP errors. |
| `app/api.py` | HTTP routes. Each one calls a single service function. |
| `app/llm.py` | Builds the Ollama chat model. All LLM calls go through `get_chat_model()`. |
| `app/chat.py` | `POST /chat`: sends one message to the LLM, no tools and no memory. Returns 503 when Ollama is unreachable. |
| `app/agent/tools.py` | Service functions wrapped as LLM tools, plus the tool set for each specialist. Docstrings are what the model reads. `customer_id` is an injected argument the model never sees. |
| `app/agent/prompts.py` | System prompts for the single agent, the coordinator and each specialist. |
| `app/agent/loop.py` | Tool-calling agent as a plain loop: model, tools, model, until no tool calls. |
| `app/agent/graph.py` | The same agent as a LangGraph graph: model node, tools node, conditional edge. `build_agent_graph(tools, prompt)` also builds each specialist. |
| `app/agent/multi.py` | Coordinator routes each message to one specialist: accounts, transactions, service or general. State is checkpointed per `thread_id` and stores the owning customer. |
| `app/agent/memory.py` | SQLite checkpointer, and the token-budget window of history sent to each model call. |
| `app/sessions.py` | Read or delete one of the logged-in customer's stored conversations. |
| `app/agent/trace.py` | `trace()`: per-node console output with timing, at the detail `BANKBOT_TRACE` sets. |
| `app/redaction.py` | `redact()` masks emails, PAN, Aadhaar, phone and account numbers. `RedactingFilter` applies it to the uvicorn access log. |
| `app/main.py` | App setup, table creation, error-to-status mapping. |
| `scripts/seed.py` | Synthetic data generator (fixed random seed). |

## Endpoints

| Method | Path |
|--------|------|
| POST | `/auth/token` (form fields `username` = email, `password`; no token needed) |
| GET | `/me/accounts` |
| GET | `/accounts/{account_number}/balance` |
| GET | `/accounts/{account_number}/transactions?limit=10` |
| GET | `/accounts/{account_number}/transactions/{transaction_id}` |
| GET | `/accounts/{account_number}/statement?from_date=YYYY-MM-DD&to_date=YYYY-MM-DD` |
| POST | `/me/service-requests` |
| GET | `/me/service-requests` |
| POST | `/chat` (LLM only) |
| POST | `/agent` (LLM with bank tools, plain loop) |
| POST | `/agent/graph` (same agent, LangGraph) |
| POST | `/agent/multi` (coordinator plus specialist agents; send `thread_id` to continue a conversation) |
| GET | `/sessions/{thread_id}` (stored conversation) |
| DELETE | `/sessions/{thread_id}` |

`/me` is the customer in the token. Another customer's account number, transaction or `thread_id` returns 404, the same as one that does not exist.

Logs: the trace is off by default, and the uvicorn access log masks account numbers in request paths. Redaction is pattern-based, so customer names and free-text addresses are not masked: `redacted` mode still prints them when a customer types them.

Known gaps: no rate limit or lockout on `/auth/token`, no way to revoke a token before it expires, and stored conversations (`bankbot_sessions.db`) keep full message text with no expiry.
