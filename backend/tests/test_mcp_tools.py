"""
test_mcp_tools.py
=================
Tests the MCP server directly (no HTTP, no SSE transport):
  1. list_tools() returns exactly 6 tools with the expected names.
  2. Each tool has a non-empty description and a valid inputSchema.
  3. call_tool() for 'retrieve_context' returns TextContent (end-to-end handler smoke test).
  4. call_tool() with an unknown tool name returns an error payload (not a crash).

No real API keys are needed — RAGPipeline and MemoryManager are mocked.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


EXPECTED_TOOLS = {
    "retrieve_context",
    "save_user_memory",
    "get_user_history",
    "generate_question",
    "evaluate_answer",
    "company_research",
}


@pytest.fixture(autouse=True)
def inject_mcp_deps():
    """
    Inject mock RAGPipeline and MemoryManager into the MCP server module
    before each test, then restore None afterwards.
    """
    import app.services.mcp_server as mcp_mod

    mock_rag = MagicMock()
    mock_rag.query = AsyncMock(return_value={
        "success": True,
        "results": [{"content": "Google values focus on Googleyness.", "filename": "google.txt", "similarity_score": 0.9}],
        "total_found": 1,
    })

    mock_memory = MagicMock()

    from app.services.mcp_server import init_mcp_server
    init_mcp_server(memory_manager=mock_memory, rag_pipeline=mock_rag)

    yield

    # Teardown — reset globals
    mcp_mod._memory_manager = None
    mcp_mod._rag_pipeline = None
    mcp_mod._company_research = None
    mcp_mod._save_memory_tool = None
    mcp_mod._get_history_tool = None
    mcp_mod._retrieve_context_tool = None
    mcp_mod._evaluate_answer_tool = None


@pytest.mark.asyncio
async def test_mcp_list_tools_returns_six():
    """MCP server must advertise exactly 6 tools."""
    from app.services.mcp_server import list_tools
    tools = await list_tools()
    assert len(tools) == 6, f"Expected 6 tools, got {len(tools)}: {[t.name for t in tools]}"


@pytest.mark.asyncio
async def test_mcp_list_tools_correct_names():
    """All 6 expected tool names must be present."""
    from app.services.mcp_server import list_tools
    tools = await list_tools()
    names = {t.name for t in tools}
    assert names == EXPECTED_TOOLS, f"Tool name mismatch. Got: {names}"


@pytest.mark.asyncio
async def test_mcp_tools_have_descriptions_and_schema():
    """Every tool must have a non-empty description and a valid inputSchema."""
    from app.services.mcp_server import list_tools
    tools = await list_tools()
    for tool in tools:
        assert tool.description and len(tool.description) > 10, \
            f"Tool '{tool.name}' has a missing or too-short description"
        assert isinstance(tool.inputSchema, dict), \
            f"Tool '{tool.name}' inputSchema is not a dict"
        assert tool.inputSchema.get("type") == "object", \
            f"Tool '{tool.name}' inputSchema.type should be 'object'"
        assert "properties" in tool.inputSchema, \
            f"Tool '{tool.name}' inputSchema missing 'properties'"


@pytest.mark.asyncio
async def test_mcp_call_retrieve_context_returns_text_content():
    """
    Calling retrieve_context should return a list with one TextContent item
    whose text is a JSON string.
    """
    import json
    from app.services.mcp_server import call_tool

    results = await call_tool(
        name="retrieve_context",
        arguments={"query": "Google leadership principles", "max_results": 2},
    )

    assert len(results) == 1, "Expected exactly one TextContent item"
    assert results[0].type == "text", "TextContent.type should be 'text'"

    # The text should be valid JSON
    parsed = json.loads(results[0].text)
    assert isinstance(parsed, dict), "TextContent.text should be a JSON object"


@pytest.mark.asyncio
async def test_mcp_call_unknown_tool_returns_error_not_crash():
    """
    Calling an unknown tool name should return an error payload in TextContent,
    not raise an unhandled exception.
    """
    import json
    from app.services.mcp_server import call_tool

    results = await call_tool(name="nonexistent_tool", arguments={})

    assert len(results) == 1
    parsed = json.loads(results[0].text)
    assert "error" in parsed, "Unknown tool call should return {'error': ...}"
