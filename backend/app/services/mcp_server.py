"""
CoachMate MCP Server
====================
Implements a proper Model Context Protocol server that exposes CoachMate's
coaching tools over SSE / JSON-RPC so any MCP-compatible LLM client can
discover and call them dynamically.

Tools exposed:
  • retrieve_context    — semantic search over the RAG knowledge base
  • save_user_memory    — persist preferences / goals / insights / traits
  • get_user_history    — fetch a user's profile and past activity
  • generate_question   — RAG-grounded behavioral interview question
  • evaluate_answer     — STAR-framework evaluation of a candidate answer
  • company_research    — real-time company insights for interview prep

The server is wired into FastAPI via SseServerTransport in api/routes/mcp_routes.py.
"""

import json
import logging
from typing import Any, List, Optional

from mcp.server import Server
from mcp import types

from app.services.memory.memory_manager import MemoryManager
from app.services.rag.rag_pipeline import RAGPipeline
from app.services.agent.company_research import CompanyResearchTool
from app.services.agent.tools.save_user_memory import SaveUserMemoryTool, SaveUserMemoryInput
from app.services.agent.tools.get_user_history import GetUserHistoryTool, GetUserHistoryInput
from app.services.agent.tools.retrieve_context import RetrieveContextTool, RetrieveContextInput
from app.services.agent.tools.interview_tools import EvaluateAnswerTool, EvaluateAnswerInput

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Singleton MCP server instance (created once at import time; mounted in main.py)
# ─────────────────────────────────────────────────────────────────────────────
mcp_server = Server("CoachMate")

# Lazy-initialised service dependencies (injected via init_mcp_server)
_memory_manager: Optional[MemoryManager] = None
_rag_pipeline: Optional[RAGPipeline] = None
_company_research: Optional[CompanyResearchTool] = None
_save_memory_tool: Optional[SaveUserMemoryTool] = None
_get_history_tool: Optional[GetUserHistoryTool] = None
_retrieve_context_tool: Optional[RetrieveContextTool] = None
_evaluate_answer_tool: Optional[EvaluateAnswerTool] = None


def init_mcp_server(
    memory_manager: MemoryManager,
    rag_pipeline: RAGPipeline,
) -> None:
    """Inject service dependencies into the MCP server at app startup."""
    global _memory_manager, _rag_pipeline, _company_research
    global _save_memory_tool, _get_history_tool, _retrieve_context_tool, _evaluate_answer_tool

    _memory_manager = memory_manager
    _rag_pipeline = rag_pipeline
    _company_research = CompanyResearchTool()

    _save_memory_tool = SaveUserMemoryTool(memory_manager)
    _get_history_tool = GetUserHistoryTool(memory_manager)
    _retrieve_context_tool = RetrieveContextTool(rag_pipeline)
    _evaluate_answer_tool = EvaluateAnswerTool()

    logger.info("MCP server dependencies initialised")


# ─────────────────────────────────────────────────────────────────────────────
# Tool registry — what MCP clients see when they call tools/list
# ─────────────────────────────────────────────────────────────────────────────
@mcp_server.list_tools()
async def list_tools() -> List[types.Tool]:
    """List all available tools to connected MCP clients."""
    return [
        types.Tool(
            name="save_user_memory",
            description=(
                "Save user memories, preferences, traits, goals, or insights "
                "to long-term memory for personalised coaching."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "user_id":     {"type": "string",  "description": "The user's unique identifier"},
                    "memory_type": {
                        "type": "string",
                        "description": "One of 'preference', 'trait', 'goal', 'trigger', 'insight'",
                    },
                    "memory_data": {
                        "type": "object",
                        "description": "Key-value data for the memory entry",
                    },
                    "confidence":  {"type": "number",  "description": "Confidence score 0–1 (default 0.8)"},
                },
                "required": ["user_id", "memory_type", "memory_data"],
            },
        ),
        types.Tool(
            name="get_user_history",
            description=(
                "Retrieve a comprehensive profile of a user's memories, goals, and traits "
                "to personalise interview coaching."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "user_id":      {"type": "string",  "description": "The user's unique identifier"},
                    "history_type": {
                        "type": "string",
                        "description": "One of 'all', 'preferences', 'traits', 'goals', 'triggers', 'insights', 'mood'",
                    },
                    "days_back":    {"type": "integer", "description": "How many days back to look (default 30)"},
                    "limit":        {"type": "integer", "description": "Max items to return (default 50)"},
                },
                "required": ["user_id"],
            },
        ),
        types.Tool(
            name="retrieve_context",
            description=(
                "Retrieve relevant context from the RAG knowledge base using semantic search. "
                "Use this to ground answers in company-specific documents."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query":       {"type": "string",  "description": "The search query"},
                    "max_results": {"type": "integer", "description": "Max documents to return (default 5)"},
                },
                "required": ["query"],
            },
        ),
        types.Tool(
            name="generate_question",
            description=(
                "Generate a RAG-grounded behavioral interview question for a specific company. "
                "Optionally provide a resume_user_id to personalise the question to the user's resume."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "company":        {"type": "string",  "description": "Target company name"},
                    "question_index": {"type": "integer", "description": "Question slot 1–5 in the session"},
                    "user_id":        {"type": "string",  "description": "User ID for session tracking"},
                    "general_only":   {
                        "type": "boolean",
                        "description": "If true, skip resume personalisation (default false)",
                    },
                },
                "required": ["company", "user_id"],
            },
        ),
        types.Tool(
            name="evaluate_answer",
            description=(
                "Evaluate a behavioral interview answer using the STAR framework. "
                "Returns per-component scores and actionable improvement feedback."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "answer":        {"type": "string", "description": "The candidate's answer text"},
                    "question":      {"type": "string", "description": "The interview question that was asked"},
                    "question_type": {
                        "type": "string",
                        "description": "One of 'general', 'leadership', 'teamwork', 'problem-solving', 'failure', 'results'",
                    },
                },
                "required": ["answer"],
            },
        ),
        types.Tool(
            name="company_research",
            description=(
                "Get real-time insights about a company — recent news, product updates, "
                "hiring trends, and culture signals — to enrich interview preparation."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "company":    {"type": "string", "description": "The company name"},
                    "categories": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Categories to fetch: 'news', 'product', 'hiring', 'culture'",
                    },
                },
                "required": ["company"],
            },
        ),
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Tool dispatcher — receives JSON-RPC call_tool requests and routes them
# ─────────────────────────────────────────────────────────────────────────────
@mcp_server.call_tool()
async def call_tool(name: str, arguments: dict) -> List[types.TextContent]:
    """Execute a tool request from an MCP client."""
    logger.info("MCP call_tool: %s  args=%s", name, list(arguments.keys()))

    try:
        if name == "save_user_memory":
            result = await _save_memory_tool.execute(arguments)
            text = json.dumps(result.data if result.success else {"error": result.error_message})

        elif name == "get_user_history":
            result = await _get_history_tool.execute(arguments)
            text = json.dumps(result.data if result.success else {"error": result.error_message})

        elif name == "retrieve_context":
            result = await _retrieve_context_tool.execute(arguments)
            text = json.dumps(result.data if result.success else {"error": result.error_message})

        elif name == "generate_question":
            text = await _handle_generate_question(arguments)

        elif name == "evaluate_answer":
            result = await _evaluate_answer_tool.execute(arguments)
            text = json.dumps(result.data if result.success else {"error": result.error_message})

        elif name == "company_research":
            company = arguments.get("company", "")
            categories = arguments.get("categories") or ["news", "product", "hiring", "culture"]
            result = await _company_research.get_company_insights(company, categories)
            # CompanyInsight dataclass objects are not JSON-serialisable by default
            result_serialisable = {
                **result,
                "insights": [
                    {
                        "title": i.title,
                        "content": i.content,
                        "source": i.source,
                        "category": i.category,
                        "relevance_score": i.relevance_score,
                        "published_date": i.published_date.isoformat(),
                    }
                    for i in (result.get("insights") or [])
                ],
            }
            text = json.dumps(result_serialisable)

        else:
            raise ValueError(f"Unknown tool: {name}")

    except Exception as e:
        logger.error("MCP call_tool '%s' error: %s", name, e)
        text = json.dumps({"error": f"Error executing tool: {e}"})

    return [types.TextContent(type="text", text=text)]


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────
async def _handle_generate_question(args: dict) -> str:
    """
    Generate a behavioral interview question via the InterviewCoachAgent.
    Imported here (not at module level) to avoid circular imports.
    """
    from app.services.agent.interview_agent import InterviewCoachAgent

    company = args.get("company", "the target company")
    user_id = args.get("user_id", "mcp_user")
    question_index = int(args.get("question_index", 1))
    general_only = bool(args.get("general_only", False))

    agent = InterviewCoachAgent(_rag_pipeline, _memory_manager)
    question = await agent.generate_question(
        company=company,
        user_id=user_id,
        question_index=question_index,
        general_behavioral_only=general_only,
    )
    return json.dumps({"question": question, "company": company, "question_index": question_index})
