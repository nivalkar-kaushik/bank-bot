"""Console trace of what each graph node does, for learning and debugging.

BANKBOT_TRACE picks how much of each message is printed:

    off       nothing (default)
    meta      what happened, never what was said: message type, tool names, argument
              names, text length, timing
    redacted  message text with identifiers masked by app.redaction.redact()
    full      message text as is; prints customer data, so synthetic data only

Text lines passed to trace() are written by this code base, not by the customer or
the model, and must not contain message text. They are still redacted in every mode
except full.
"""

import os
import sys
from enum import StrEnum

from langchain_core.messages import BaseMessage, ToolMessage

from app.redaction import redact


class TraceMode(StrEnum):
    OFF = "off"
    META = "meta"
    REDACTED = "redacted"
    FULL = "full"


def _mode_from_env() -> TraceMode:
    value = os.getenv("BANKBOT_TRACE", TraceMode.OFF).strip().lower()
    try:
        return TraceMode(value)
    except ValueError:
        choices = ", ".join(m.value for m in TraceMode)
        raise ValueError(f"BANKBOT_TRACE must be one of: {choices}; got {value!r}") from None


TRACE_MODE = _mode_from_env()
if TRACE_MODE is TraceMode.FULL:
    print("WARNING: BANKBOT_TRACE=full prints unredacted customer data. Use synthetic data only.",
          file=sys.stderr, flush=True)


def _describe(item: BaseMessage) -> str:
    """One line for a message, at the detail TRACE_MODE allows."""
    kind = type(item).__name__
    tool_calls = getattr(item, "tool_calls", None)
    if TRACE_MODE is TraceMode.META:
        if tool_calls:
            calls = ", ".join(f"{c['name']}({', '.join(c['args'])})" for c in tool_calls)
            return f"{kind}: tool_calls -> {calls}"
        source = f"{item.name} -> " if isinstance(item, ToolMessage) else ""
        return f"{kind}: {source}{len(str(item.content))} chars"

    if tool_calls:
        calls = ", ".join(f"{c['name']}({c['args']})" for c in tool_calls)
        line = f"{kind}: tool_calls -> {calls}"
    else:
        line = f"{kind}: {item.content}"
    return line if TRACE_MODE is TraceMode.FULL else redact(line)


def trace(node: str, item: BaseMessage | str, elapsed: float | None = None) -> None:
    """Print one line for a node. elapsed, in seconds, is appended when given."""
    if TRACE_MODE is TraceMode.OFF:
        return
    if isinstance(item, str):
        line = item if TRACE_MODE is TraceMode.FULL else redact(item)
    else:
        line = _describe(item)
    suffix = f"  ({elapsed:.1f}s)" if elapsed is not None else ""
    print(f"[{node}] {line}{suffix}", flush=True)
