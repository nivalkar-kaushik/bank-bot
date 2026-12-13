"""Run the MCP server: uv run python -m mcp_server"""

from mcp_server.server import HOST, PORT, mcp

if __name__ == "__main__":
    mcp.run("streamable-http", host=HOST, port=PORT)
