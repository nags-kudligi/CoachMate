"""Tests MCP client → server protocol round-trip (in-memory transport)."""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.mcp_client import (
    CoachMateMCPClient,
    normalize_tool_args,
    validate_agent_plan,
)


@pytest.fixture(autouse=True)
def inject_mcp_deps():
    import app.services.mcp_server as mcp_mod
    from app.services.mcp_server import init_mcp_server

    mock_rag = MagicMock()
    mock_rag.query = AsyncMock(return_value={
        "success": True,
        "results": [{"content": "Leadership principles.", "filename": "guide.txt"}],
        "total_found": 1,
    })
    mock_memory = MagicMock()
    init_mcp_server(memory_manager=mock_memory, rag_pipeline=mock_rag)
    yield
    mcp_mod._memory_manager = None
    mcp_mod._rag_pipeline = None
    mcp_mod._company_research = None
    mcp_mod._save_memory_tool = None
    mcp_mod._get_history_tool = None
    mcp_mod._retrieve_context_tool = None
    mcp_mod._evaluate_answer_tool = None


def test_normalize_tool_args_aliases():
    args = normalize_tool_args("evaluate_answer", {"response": "my answer", "question_text": "Q?"})
    assert args == {"answer": "my answer", "question": "Q?"}


def test_validate_agent_plan_falls_back():
    available = {"retrieve_context", "evaluate_answer"}
    chosen = validate_agent_plan("nonexistent", available, intent="interview")
    assert chosen == "retrieve_context"


@pytest.mark.asyncio
async def test_mcp_client_list_tools_via_protocol():
    client = CoachMateMCPClient()
    names = await client.list_tool_names(refresh=True)
    assert "evaluate_answer" in names
    assert "generate_question" in names
    assert len(names) == 6


@pytest.mark.asyncio
async def test_mcp_client_call_tool_round_trip():
    client = CoachMateMCPClient()
    payload = await client.call_tool(
        "evaluate_answer",
        {
            "answer": (
                "Situation: I led a team. Task: Ship a feature. "
                "Action: I coordinated engineers. Result: We launched on time."
            ),
            "question": "Tell me about leadership.",
            "question_type": "leadership",
        },
        intent="interview",
    )
    assert payload.get("_mcp_tool") == "evaluate_answer"
    assert "error" not in payload or payload.get("evaluation") is not None
    ev = payload.get("evaluation") or payload
    assert "overall_score" in ev


@pytest.mark.asyncio
async def test_mcp_client_retrieve_context_json_payload():
    client = CoachMateMCPClient()
    payload = await client.call_tool(
        "retrieve_context",
        {"query": "Google leadership", "max_results": 2},
        intent="interview",
    )
    assert payload.get("_mcp_tool") == "retrieve_context"
    raw = json.dumps(payload)
    assert "leadership" in raw.lower() or "error" not in payload
