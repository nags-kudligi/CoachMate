"""CoachMate FastAPI application entry point."""

import os
import logging

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

from app.core.config import settings
from app.services.rag.rag_pipeline import RAGPipeline
from app.services.agent.interview_agent import InterviewCoachAgent
from app.services.agent.coaching_agent import CoachingAgent
from app.services.memory.memory_manager import MemoryManager
from app.services.mcp_server import init_mcp_server
from app.api.routes import chat, documents, resume
from starlette.routing import Mount, Route

from app.api.routes.mcp_routes import MCPSseApp, transport
from app.models.schemas import RAGQueryRequest, RAGQueryResponse

logger = logging.getLogger(__name__)

app = FastAPI(
    title="CoachMate — Behavioral Interview Coach API",
    description=(
        "GenAI behavioral interview coaching with RAG, MCP client→server flow, "
        "and multi-agent tooling."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag_pipeline = RAGPipeline()
memory_manager = MemoryManager()
interview_coach_agent = InterviewCoachAgent(rag_pipeline, memory_manager)
coaching_agent = CoachingAgent(rag_pipeline, memory_manager)


def get_rag_pipeline() -> RAGPipeline:
    return rag_pipeline


def get_memory_manager() -> MemoryManager:
    return memory_manager


app.include_router(chat.router,      prefix="/api/chat",      tags=["chat"],
                   dependencies=[Depends(get_memory_manager)])
app.include_router(documents.router, prefix="/api/documents", tags=["documents"],
                   dependencies=[Depends(get_rag_pipeline)])
app.include_router(resume.router,    prefix="/api/resume",    tags=["resume"],
                   dependencies=[Depends(get_rag_pipeline)])
# MCP SSE transport — raw ASGI mounts (see mcp_routes.py for why not FastAPI router)
app.routes.append(Route("/api/mcp/sse", endpoint=MCPSseApp()))
app.routes.append(Mount("/api/mcp/messages", app=transport.handle_post_message))


@app.on_event("startup")
async def startup_event():
    """Initialise directories and inject dependencies into the MCP server."""
    os.makedirs(settings.upload_dir, exist_ok=True)
    os.makedirs(settings.chroma_persist_directory, exist_ok=True)
    init_mcp_server(memory_manager=memory_manager, rag_pipeline=rag_pipeline)

    from app.services.mcp_client import get_mcp_client
    try:
        tool_names = await get_mcp_client().list_tool_names(refresh=True)
        logger.info("MCP client warmed — %d tools discovered", len(tool_names))
    except Exception as exc:
        logger.warning("MCP client warm-up skipped: %s", exc)

    logger.info("CoachMate API v2.0 started")
    logger.info("Vector DB: %s", settings.chroma_persist_directory)
    logger.info("Upload dir: %s", settings.upload_dir)
    logger.info("MCP endpoint: /api/mcp/sse")

    print("🚀 CoachMate API v2.0 started successfully!")
    print(f"📚 Vector DB:   {settings.chroma_persist_directory}")
    print(f"📁 Upload dir:  {settings.upload_dir}")
    print(f"🔌 MCP server:  /api/mcp/sse  (SSE)  |  /api/mcp/messages  (JSON-RPC)")
    print(f"🤖 Chat flow:   MCP client → MCP server (list_tools / call_tool)")


@app.get("/")
async def root():
    return {
        "message": "CoachMate — Behavioral Interview Coach API",
        "version": "2.0.0",
        "status": "running",
        "mcp_endpoint": "/api/mcp/sse",
    }


@app.get("/health")
async def health_check():
    try:
        rag_stats = await rag_pipeline.get_collection_stats()
        return {
            "status": "healthy",
            "services": {
                "rag_pipeline":       "operational" if not rag_stats.get("error") else "degraded",
                "memory_manager":     "operational",
                "mcp_orchestrator":   "operational",
                "mcp_client":         "operational",
                "mcp_server":         "operational",
            },
            "vector_db_stats": rag_stats,
            "mcp": {
                "sse_endpoint":      "/api/mcp/sse",
                "messages_endpoint": "/api/mcp/messages",
                "tools": [
                    "retrieve_context", "save_user_memory", "get_user_history",
                    "generate_question", "evaluate_answer", "company_research",
                ],
            },
        }
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "error": str(e)},
        )


@app.post("/api/query")
async def query_knowledge_base(
    request: RAGQueryRequest,
    rag: RAGPipeline = Depends(get_rag_pipeline),
):
    """Query the RAG knowledge base directly."""
    response = await rag.query(query_text=request.query, max_results=request.max_results)
    if response["success"]:
        return RAGQueryResponse(
            query=request.query,
            results=response["results"],
            total_found=response["total_found"],
        )
    raise HTTPException(status_code=500, detail=response.get("error", "Query failed"))


@app.get("/api/stats")
async def get_system_stats(
    rag: RAGPipeline = Depends(get_rag_pipeline),
):
    """Get system statistics including RAG collection size and tool inventory."""
    rag_stats = await rag.get_collection_stats()
    return {
        "rag_pipeline": rag_stats,
        "agents": {
            "interview_coach": interview_coach_agent.get_available_tools(),
            "coaching": coaching_agent.get_available_tools(),
        },
        "memory_manager": {"status": "operational"},
        "mcp": {"status": "operational", "endpoint": "/api/mcp/sse"},
    }


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
    )
