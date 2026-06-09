"""
CoachingAgent — general coaching using Claude + RAG + memory tools.
"""

import logging
from typing import Any, Dict, List, Optional

from app.services.claude_service import ClaudeService
from app.services.agent.planner import CoachingPlanner, ExecutionPlan
from app.services.agent.tools.retrieve_context import RetrieveContextTool
from app.services.agent.tools.save_user_memory import SaveUserMemoryTool
from app.services.agent.tools.get_user_history import GetUserHistoryTool
from app.services.rag.rag_pipeline import RAGPipeline
from app.services.memory.memory_manager import MemoryManager

logger = logging.getLogger(__name__)


class CoachingAgent:
    """General-purpose coaching agent with tool planning."""

    def __init__(self, rag_pipeline: RAGPipeline, memory_manager: MemoryManager):
        self.rag_pipeline   = rag_pipeline
        self.memory_manager = memory_manager
        self.claude         = ClaudeService()
        self.planner        = CoachingPlanner()

        self.tools = {
            "retrieve_context":  RetrieveContextTool(rag_pipeline),
            "save_user_memory":  SaveUserMemoryTool(memory_manager),
            "get_user_history":  GetUserHistoryTool(memory_manager),
        }

    async def process_message(
        self,
        user_message: str,
        user_id: str,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        try:
            plan = await self.planner.create_plan(user_message, user_id, conversation_history)
            execution_results = await self._execute_plan(plan, user_id)

            rag_context  = self._extract_rag_context(execution_results)
            user_memory  = self._extract_user_memory(execution_results)

            response_text = await self.claude.coach_chat(
                user_message=user_message,
                conversation_history=conversation_history,
                rag_context=rag_context,
                user_memory=user_memory,
            )

            return {
                "success": True,
                "response": response_text,
                "tools_used": [s.tool_name for s in plan.steps],
                "execution_results": execution_results,
            }
        except Exception as e:
            logger.error(f"CoachingAgent.process_message error: {e}")
            return {
                "success": False,
                "error": str(e),
                "response": "I encountered an error. Please try again.",
                "tools_used": [],
            }

    async def _execute_plan(self, plan: ExecutionPlan, user_id: str) -> Dict[str, Any]:
        results = {}
        for step in plan.steps:
            if step.tool_name not in self.tools:
                results[step.tool_name] = {"success": False, "error": "Tool not found"}
                continue
            try:
                params = {**step.parameters, "user_id": user_id}
                result = await self.tools[step.tool_name].execute(params)
                results[step.tool_name] = {"success": result.success, "data": result.data, "error": result.error_message}
            except Exception as e:
                results[step.tool_name] = {"success": False, "error": str(e)}
        return results

    def _extract_rag_context(self, results: Dict[str, Any]) -> str:
        r = results.get("retrieve_context", {})
        if r.get("success") and r.get("data", {}).get("results"):
            return "\n".join(doc["content"][:300] for doc in r["data"]["results"][:3])
        return ""

    def _extract_user_memory(self, results: Dict[str, Any]) -> str:
        r = results.get("get_user_history", {})
        if r.get("success") and r.get("data"):
            s = r["data"].get("summary", {})
            parts = []
            if s.get("goals_count", 0):   parts.append(f"{s['goals_count']} goals")
            if s.get("traits_count", 0):  parts.append(f"{s['traits_count']} traits")
            return "User profile: " + ", ".join(parts) if parts else ""
        return ""

    def get_available_tools(self) -> List[str]:
        return list(self.tools.keys())
