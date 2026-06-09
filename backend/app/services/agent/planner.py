"""CoachingPlanner — uses Claude to create general coaching execution plans."""

import json
import logging
from typing import Any, Dict, List, Optional

from pydantic import BaseModel
from app.services.claude_service import ClaudeService

logger = logging.getLogger(__name__)


class PlanStep(BaseModel):
    tool_name:   str
    parameters:  Dict[str, Any]
    description: str
    depends_on:  List[str] = []


class ExecutionPlan(BaseModel):
    steps:           List[PlanStep]
    reasoning:       str
    confidence:      float
    estimated_steps: int


AVAILABLE_TOOLS = {
    "retrieve_context": {
        "description": "Retrieve relevant documents from the RAG knowledge base",
        "parameters": {"query": "string", "max_results": "integer"},
    },
    "save_user_memory": {
        "description": "Save user memory (preference/trait/goal/trigger/insight)",
        "parameters": {"user_id": "string", "memory_type": "string", "memory_data": "object", "confidence": "float"},
    },
    "get_user_history": {
        "description": "Retrieve user's historical data and preferences",
        "parameters": {"user_id": "string", "history_type": "string", "days_back": "integer", "limit": "integer"},
    },
}


class CoachingPlanner:
    def __init__(self):
        self.claude = ClaudeService()

    async def create_plan(
        self,
        user_query: str,
        user_id: str,
        conversation_context: Optional[List[Dict[str, Any]]] = None,
    ) -> ExecutionPlan:

        system = (
            "You are a behavioral coaching AI planner. "
            "Return ONLY a valid JSON execution plan — no markdown, no extra text."
        )

        context_block = ""
        if conversation_context:
            context_block = "Recent:\n" + "\n".join(
                f"- {m.get('role','?')}: {str(m.get('content',''))[:120]}"
                for m in conversation_context[-3:]
            )

        user = f"""User Query: {user_query}
User ID: {user_id}
{context_block}

Available tools: {json.dumps(list(AVAILABLE_TOOLS.keys()))}

Rules:
- Info/advice requests → retrieve_context
- Learn new preference/goal → save_user_memory
- Personalisation needed → get_user_history
- Use minimum tools needed

Return ONLY:
{{
  "reasoning": "brief reason",
  "confidence": 0.8,
  "steps": [
    {{"tool_name": "tool", "parameters": {{}}, "description": "what", "depends_on": []}}
  ]
}}"""

        try:
            raw = self.claude._chat(system, user, max_tokens=600, temperature=0.1)
            raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            data = json.loads(raw)
            steps = [PlanStep(**s) for s in data.get("steps", [])]
            return ExecutionPlan(
                steps=steps,
                reasoning=data.get("reasoning", ""),
                confidence=float(data.get("confidence", 0.7)),
                estimated_steps=len(steps),
            )
        except Exception as e:
            logger.warning(f"CoachingPlanner fallback: {e}")
            return ExecutionPlan(
                steps=[PlanStep(
                    tool_name="retrieve_context",
                    parameters={"query": user_query, "max_results": 3},
                    description="Retrieve relevant context",
                )],
                reasoning="Fallback: retrieve context",
                confidence=0.4,
                estimated_steps=1,
            )
