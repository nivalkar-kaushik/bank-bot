"""An MCP host in one file: the local Ollama model answers a question using the MCP server's tools.

The host sits between the model and the MCP server. The model never talks to the server:
1. tools/list: fetch the tool schemas from the MCP server.
2. Send the question plus those schemas to Ollama.
3. For each tool call the model asks for, run tools/call on the MCP server (with the
   customer's JWT) and send the result back to the model as a ToolMessage.
4. Repeat until the model answers without a tool call.

Needs the REST API (login), the MCP server and Ollama running:
    uv run fastapi dev app/main.py
    uv run python -m mcp_server
    uv run python -m scripts.mcp_ollama_demo "what's my balance?" [email]
"""

import asyncio
import json
import sys

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.agent.loop import MAX_LLM_CALLS
from app.agent.prompts import single_agent_prompt
from app.llm import get_chat_model
from scripts.mcp_client_demo import connect, login


def to_model_tool(tool) -> dict:
    """Turn an MCP tool listing into the function-calling format the chat model takes."""
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool.input_schema,
        },
    }


def result_text(result) -> str:
    """The tool result as the text the model reads."""
    if result.is_error:
        text = " ".join(getattr(block, "text", "") for block in result.content)
        return json.dumps({"error": text})
    if result.structured_content is not None:
        return json.dumps(result.structured_content)
    return " ".join(getattr(block, "text", "") for block in result.content)


async def main(question: str, email: str) -> None:
    token = login(email)

    async with connect(token) as client:
        mcp_tools = (await client.list_tools()).tools
        print(f"[host] tools/list -> {len(mcp_tools)} tools from the MCP server")
        llm = get_chat_model().bind_tools([to_model_tool(t) for t in mcp_tools])

        messages = [SystemMessage(single_agent_prompt()), HumanMessage(question)]
        print(f"[host] question: {question}")

        for _ in range(MAX_LLM_CALLS):
            reply: AIMessage = await llm.ainvoke(messages)
            messages.append(reply)

            if not reply.tool_calls:
                print(f"\n[model] {reply.content}")
                return

            for call in reply.tool_calls:
                print(f"[model] wants {call['name']}({call['args']})")
                result = await client.call_tool(call["name"], call["args"])
                text = result_text(result)
                status = "error" if result.is_error else "ok"
                print(f"[host]  tools/call {call['name']} -> {status}: {text[:150]}")
                messages.append(ToolMessage(text, tool_call_id=call["id"], name=call["name"]))

        print(f"\n[host] stopped after {MAX_LLM_CALLS} model calls without a final answer")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Usage: uv run python -m scripts.mcp_ollama_demo "your question" [email]')
    asyncio.run(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "asha@example.com"))
