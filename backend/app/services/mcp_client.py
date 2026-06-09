"""MCP client — connects to CoachMate's MCP server via the official protocol."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Set

from mcp.client.session import ClientSession
from mcp.shared.memory import create_connected_server_and_client_session

from app.services.mcp_server import mcp_server

logger = logging.getLogger(__name__)

# Common LLM schema mistakes → MCP tool schema
_ARG_ALIASES: Dict[str, Dict[str, str]] = {
    "evaluate_answer": {
        "question_text": "question",
        "response": "answer",
        "candidate_answer": "answer",
    },
    "generate_question": {
        "company_name": "company",
        "resume_user_id": "user_id",
    },
    "retrieve_context": {
        "search_query": "query",
        "q": "query",
    },
    "company_research": {
        "company_name": "company",
    },
    "get_user_history": {
        "history_type": "history_type",
    },
    "save_user_memory": {
        "memory": "memory_data",
    },
}

_FALLBACK_TOOL_BY_INTENT: Dict[str, str] = {
    "interview": "retrieve_context",
    "resume": "get_user_history",
    "coaching": "get_user_history",
    "ambiguous": "retrieve_context",
}


def normalize_tool_args(tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Fix common LLM / caller schema mistakes before call_tool."""
    aliases = _ARG_ALIASES.get(tool_name, {})
    normalized: Dict[str, Any] = {}
    for key, value in arguments.items():
        normalized[aliases.get(key, key)] = value
    return normalized


def validate_agent_plan(
    tool_name: str,
    available_tools: Set[str],
    *,
    intent: str = "coaching",
) -> str:
    """Ensure the chosen tool exists in the MCP catalogue; fall back safely."""
    if tool_name in available_tools:
        return tool_name
    fallback = _FALLBACK_TOOL_BY_INTENT.get(intent, "retrieve_context")
    if fallback in available_tools:
        logger.warning("Tool '%s' not in MCP catalogue; falling back to '%s'", tool_name, fallback)
        return fallback
    return next(iter(available_tools))


def _parse_call_tool_result(result: Any) -> Dict[str, Any]:
    """Extract JSON payload from MCP CallToolResult."""
    if getattr(result, "isError", False):
        text = ""
        if result.content:
            block = result.content[0]
            text = getattr(block, "text", str(block))
        try:
            return json.loads(text) if text else {"error": "MCP tool returned an error"}
        except json.JSONDecodeError:
            return {"error": text or "MCP tool returned an error"}

    if not result.content:
        return {}

    block = result.content[0]
    text = getattr(block, "text", "")
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {"result": parsed}
    except json.JSONDecodeError:
        return {"text": text}


class CoachMateMCPClient:
    """
    MCP client that runs initialize → list_tools → call_tool over the real protocol.

    Uses in-memory transport (same pattern as the MCP SDK test helpers) so the FastAPI
    app executes tools through ClientSession rather than calling Python handlers directly.
    """

    def __init__(self) -> None:
        self._cached_tool_names: Optional[Set[str]] = None

    @asynccontextmanager
    async def session(self) -> AsyncIterator[ClientSession]:
        async with create_connected_server_and_client_session(mcp_server) as client_session:
            yield client_session

    async def list_tool_names(self, *, refresh: bool = False) -> Set[str]:
        if self._cached_tool_names is not None and not refresh:
            return self._cached_tool_names

        async with self.session() as client_session:
            listed = await client_session.list_tools()
            names = {t.name for t in listed.tools}
            self._cached_tool_names = names
            logger.info("MCP client discovered %d tools: %s", len(names), sorted(names))
            return names

    async def call_tool(
        self,
        name: str,
        arguments: Optional[Dict[str, Any]] = None,
        *,
        intent: str = "coaching",
    ) -> Dict[str, Any]:
        """Full client→server round-trip: validate tool, normalize args, call_tool."""
        args = normalize_tool_args(name, dict(arguments or {}))
        available = await self.list_tool_names()
        tool_name = validate_agent_plan(name, available, intent=intent)

        async with self.session() as client_session:
            logger.info("MCP client call_tool: %s args=%s", tool_name, list(args.keys()))
            result = await client_session.call_tool(tool_name, args)
            payload = _parse_call_tool_result(result)
            payload["_mcp_tool"] = tool_name
            return payload

    async def call_tools(
        self,
        plan: List[tuple[str, Dict[str, Any]]],
        *,
        intent: str = "coaching",
    ) -> List[Dict[str, Any]]:
        """Execute a sequence of MCP tool calls in one session."""
        available = await self.list_tool_names()
        async with self.session() as client_session:
            outputs: List[Dict[str, Any]] = []
            for name, arguments in plan:
                args = normalize_tool_args(name, dict(arguments))
                tool_name = validate_agent_plan(name, available, intent=intent)
                result = await client_session.call_tool(tool_name, args)
                payload = _parse_call_tool_result(result)
                payload["_mcp_tool"] = tool_name
                outputs.append(payload)
            return outputs


def load_skills_markdown() -> str:
    """Load docs/SKILLS.md for tool-selection guidance."""
    candidates = [
        Path(__file__).resolve().parents[3] / "docs" / "SKILLS.md",
        Path(__file__).resolve().parents[2] / "docs" / "SKILLS.md",
    ]
    for path in candidates:
        if path.is_file():
            return path.read_text(encoding="utf-8")
    return ""


_mcp_client: Optional[CoachMateMCPClient] = None


def get_mcp_client() -> CoachMateMCPClient:
    global _mcp_client
    if _mcp_client is None:
        _mcp_client = CoachMateMCPClient()
    return _mcp_client
