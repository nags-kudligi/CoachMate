"""
MCP HTTP transport routes for CoachMate.

Mounts two endpoints:
  GET  /api/mcp/sse       — SSE stream for MCP client connection
  POST /api/mcp/messages  — JSON-RPC message handler

Any MCP-compatible client (Claude Desktop, LangChain MCP adapter, etc.) can
connect to /api/mcp/sse and receive the full tool catalogue dynamically.
"""

import logging

from fastapi import APIRouter, Request
from mcp.server.sse import SseServerTransport

from app.services.mcp_server import mcp_server

logger = logging.getLogger(__name__)

router = APIRouter()

# One shared transport instance for the lifetime of the application
transport = SseServerTransport("/api/mcp/messages")


@router.get("/sse")
async def mcp_sse_endpoint(request: Request):
    """
    Establish an SSE connection for an MCP client.
    The client sends an HTTP GET here; we hand over the connection to the
    MCP server which streams events back and listens for JSON-RPC calls.
    """
    logger.info("MCP SSE connection established from %s", request.client)
    async with transport.connect_sse(
        request.scope, request.receive, request._send  # noqa: SLF001
    ) as streams:
        await mcp_server.run(
            streams[0],
            streams[1],
            mcp_server.create_initialization_options(),
        )


@router.post("/messages")
async def mcp_messages_endpoint(request: Request):
    """
    Handle incoming JSON-RPC messages from the MCP client.
    The client POSTs here after establishing the SSE connection.
    """
    await transport.handle_post_message(
        request.scope, request.receive, request._send  # noqa: SLF001
    )
