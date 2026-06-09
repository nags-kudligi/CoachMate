"""InterviewPlanner — uses Claude to create tool execution plans."""

import json
import logging
from typing import Any, Dict, List, Optional

from pydantic import BaseModel
from app.services.claude_service import ClaudeService

logger = logging.getLogger(__name__)


class InterviewPlanStep(BaseModel):
    tool_name:   str
    parameters:  Dict[str, Any]
    description: str
    depends_on:  List[str] = []


class InterviewExecutionPlan(BaseModel):
    steps:           List[InterviewPlanStep]
    reasoning:       str
    confidence:      float
    estimated_steps: int


AVAILABLE_TOOLS = {
    "generate_question": {
        "description": "Generate behavioral interview questions by category and difficulty",
        "parameters": {"category": "string", "difficulty": "string", "company_type": "string"},
    },
    "evaluate_answer": {
        "description": "Evaluate behavioral interview answers using STAR framework",
        "parameters": {"answer": "string", "question": "string", "question_type": "string"},
    },
    "rewrite_answer": {
        "description": "Rewrite and improve behavioral interview answers",
        "parameters": {"original_answer": "string", "evaluation": "object", "focus_areas": "array"},
    },
    "retrieve_examples": {
        "description": "Retrieve example behavioral interview answers from the RAG knowledge base",
        "parameters": {"query": "string", "category": "string", "max_examples": "integer"},
    },
}


class InterviewPlanner:
    """Plans tool execution using Claude as the reasoning engine."""

    def __init__(self):
        self.claude = ClaudeService()

    async def create_plan(
        self,
        user_query: str,
        user_id: str,
        company: Optional[str] = None,
        conversation_context: Optional[List[Dict[str, Any]]] = None,
    ) -> InterviewExecutionPlan:

        system = (
            "You are a behavioral interview coaching AI planner. "
            "Analyse the user request and return ONLY a JSON execution plan. "
            "No markdown, no extra text — pure JSON."
        )

        context_block = ""
        if conversation_context:
            recent = conversation_context[-3:]
            context_block = "Recent conversation:\n" + "\n".join(
                f"- {m.get('role','?')}: {str(m.get('content',''))[:150]}" for m in recent
            )

        user = f"""User Request: {user_query}
User ID: {user_id}
Company: {company or 'not specified'}
{context_block}

Available tools:
{json.dumps(AVAILABLE_TOOLS, indent=2)}

Planning rules:
- "question" / "practice" / "generate" → use generate_question
- user provides an answer → use evaluate_answer
- "improve" / "rewrite" → use rewrite_answer
- "example" / "show me" / company-specific tips / "what does X look for" → use retrieve_examples with a query that names the company or topic
- When the user asks how to prepare or what to emphasize for a company, include retrieve_examples so the knowledge base can ground the answer
- Always pick the minimum necessary tools (usually 1–2 steps)

Return ONLY this JSON:
{{
  "reasoning": "brief reasoning",
  "confidence": 0.85,
  "steps": [
    {{
      "tool_name": "tool_name",
      "parameters": {{"key": "value"}},
      "description": "what this step does",
      "depends_on": []
    }}
  ]
}}"""

        try:
            raw = self.claude._chat(system, user, max_tokens=800, temperature=0.1)
            raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            data = json.loads(raw)
            steps = [InterviewPlanStep(**s) for s in data.get("steps", [])]
            return InterviewExecutionPlan(
                steps=steps,
                reasoning=data.get("reasoning", ""),
                confidence=float(data.get("confidence", 0.7)),
                estimated_steps=len(steps),
            )
        except Exception as e:
            logger.warning(f"Planner LLM call failed ({e}), using fallback plan")
            return self._fallback_plan(user_query)

    def _fallback_plan(self, user_query: str) -> InterviewExecutionPlan:
        q = user_query.lower()
        if any(w in q for w in ["answer", "evaluate", "score", "feedback"]):
            step = InterviewPlanStep(
                tool_name="evaluate_answer",
                parameters={"answer": user_query, "question_type": "general"},
                description="Evaluate the provided answer",
            )
        elif any(w in q for w in ["example", "show", "sample"]):
            step = InterviewPlanStep(
                tool_name="retrieve_examples",
                parameters={"query": user_query, "max_examples": 3},
                description="Retrieve example answers from knowledge base",
            )
        elif any(w in q for w in ["improve", "rewrite", "better"]):
            step = InterviewPlanStep(
                tool_name="rewrite_answer",
                parameters={"original_answer": user_query, "focus_areas": ["structure", "impact"]},
                description="Rewrite and improve the answer",
            )
        else:
            step = InterviewPlanStep(
                tool_name="generate_question",
                parameters={"category": "leadership", "difficulty": "medium", "company_type": "tech"},
                description="Generate a behavioral interview question",
            )
        return InterviewExecutionPlan(steps=[step], reasoning="Fallback plan", confidence=0.5, estimated_steps=1)
