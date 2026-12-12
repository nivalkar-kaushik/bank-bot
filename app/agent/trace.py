"""Console trace of what each graph node does, for learning and debugging.

On by default in this learning project; BANKBOT_TRACE=0 turns it off. It prints
message text, including customer data, so it must be off for anything but
synthetic data.
"""

import os

from langchain_core.messages import BaseMessage

TRACE_ENABLED = os.getenv("BANKBOT_TRACE", "1") != "0"


def trace(node: str, item: BaseMessage | str, elapsed: float | None = None) -> None:
    """Print one line for a node. elapsed, in seconds, is appended when given."""
    if not TRACE_ENABLED:
        return
    if isinstance(item, str):
        line = item
    elif getattr(item, "tool_calls", None):
        calls = ", ".join(f"{c['name']}({c['args']})" for c in item.tool_calls)
        line = f"{type(item).__name__}: tool_calls -> {calls}"
    else:
        line = f"{type(item).__name__}: {item.content}"
    suffix = f"  ({elapsed:.1f}s)" if elapsed is not None else ""
    print(f"[{node}] {line}{suffix}", flush=True)
