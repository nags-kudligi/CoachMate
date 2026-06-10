"""
MCP HTTP transport routes for CoachMate.

Mounts two endpoints:
  GET  /api/mcp/sse       — SSE stream for MCP client connection
  POST /api/mcp/messages  — JSON-RPC message handler

External MCP clients (Inspector, Claude Desktop, etc.) connect to /api/mcp/sse
and POST JSON-RPC to /api/mcp/messages?session_id=...

IMPORTANT: These must be mounted as raw ASGI apps (Starlette Route/Mount), not
FastAPI @router handlers. The MCP SDK sends its own ASGI responses; wrapping
with FastAPI/Starlette request_response() causes a duplicate-response crash.
"""

import logging

from mcp.server.sse import SseServerTransport

from app.services.mcp_server import mcp_server

logger = logging.getLogger(__name__)

# Path sent to clients in the SSE "endpoint" event (absolute from server root).
transport = SseServerTransport("/api/mcp/messages/")


class MCPSseApp:
    """Raw ASGI callable for the MCP SSE stream."""

    async def __call__(self, scope, receive, send):
        client = scope.get("client")
        logger.info("MCP SSE connection established from %s", client)
        async with transport.connect_sse(scope, receive, send) as streams:
            await mcp_server.run(
                streams[0],
                streams[1],
                mcp_server.create_initialization_options(),
            )
