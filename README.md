# BankBot

A learning project: a banking assistant built up in stages with FastAPI, SQLite, LangGraph and a local Ollama model. All customer data is synthetic.

## Run

```bash
uv sync                              # install dependencies into .venv
uv run python -m scripts.seed        # reset bankbot.db with 5 synthetic customers
uv run fastapi dev app/main.py       # API on http://127.0.0.1:8000, docs at /docs
```

Requires Ollama running locally with `qwen2.5:7b` pulled (`ollama pull qwen2.5:7b`).

| Variable | Default |
|----------|---------|
| `BANKBOT_DATABASE_URL` | `sqlite:///./bankbot.db` |
| `OLLAMA_MODEL` | `qwen2.5:7b` |
| `OLLAMA_BASE_URL` | `http://localhost:11434` |
| `OLLAMA_TIMEOUT_SECONDS` | `120` |
| `OLLAMA_NUM_CTX` | `8192` (tokens the model reads per call) |
| `BANKBOT_SESSIONS_DB` | `bankbot_sessions.db` (conversation checkpoints) |
| `BANKBOT_HISTORY_TOKENS` | `3000` (history sent to each model call) |
| `BANKBOT_TRACE` | `1`: prints every graph node's output and timing to the console. Message text is included, so set `0` for anything but synthetic data |

## Layout

| Path | Role |
|------|------|
| `app/models.py` | SQLAlchemy tables. Money is stored as integer paise. |
| `app/schemas.py` | Pydantic models returned by services and routes. |
| `app/services/` | Business logic. Raises `NotFoundError` / `InvalidInputError`, never HTTP errors. |
| `app/api.py` | HTTP routes. Each one calls a single service function. |
| `app/llm.py` | Builds the Ollama chat model. All LLM calls go through `get_chat_model()`. |
| `app/chat.py` | `POST /chat`: sends one message to the LLM, no tools and no memory. Returns 503 when Ollama is unreachable. |
| `app/agent/tools.py` | Service functions wrapped as LLM tools, plus the tool set for each specialist. Docstrings are what the model reads. |
| `app/agent/prompts.py` | System prompts for the single agent, the coordinator and each specialist. |
| `app/agent/loop.py` | Tool-calling agent as a plain loop: model, tools, model, until no tool calls. |
| `app/agent/graph.py` | The same agent as a LangGraph graph: model node, tools node, conditional edge. `build_agent_graph(tools, prompt)` also builds each specialist. |
| `app/agent/multi.py` | Coordinator routes each message to one specialist: accounts, transactions, service or general. State is checkpointed per `thread_id`. |
| `app/agent/memory.py` | SQLite checkpointer, and the token-budget window of history sent to each model call. |
| `app/sessions.py` | Read or delete a stored conversation. |
| `app/agent/trace.py` | `trace()`: per-node console output with timing, on unless `BANKBOT_TRACE=0`. |
| `app/main.py` | App setup, table creation, error-to-status mapping. |
| `scripts/seed.py` | Synthetic data generator (fixed random seed). |

## Endpoints

| Method | Path |
|--------|------|
| GET | `/customers/{customer_id}/accounts` |
| GET | `/accounts/{account_number}/balance` |
| GET | `/accounts/{account_number}/transactions?limit=10` |
| GET | `/accounts/{account_number}/transactions/{transaction_id}` |
| GET | `/accounts/{account_number}/statement?from_date=YYYY-MM-DD&to_date=YYYY-MM-DD` |
| POST | `/customers/{customer_id}/service-requests` |
| GET | `/customers/{customer_id}/service-requests` |
| POST | `/chat` (LLM only) |
| POST | `/agent` (LLM with bank tools, plain loop) |
| POST | `/agent/graph` (same agent, LangGraph) |
| POST | `/agent/multi` (coordinator plus specialist agents; send `thread_id` to continue a conversation) |
| GET | `/sessions/{thread_id}` (stored conversation) |
| DELETE | `/sessions/{thread_id}` |

There is no authentication or authorisation yet: any caller can read any account, and anyone with a `thread_id` can read that conversation. Stored conversations have no expiry yet.
