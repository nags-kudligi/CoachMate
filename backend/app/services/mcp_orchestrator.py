"""MCP-driven orchestrator — routes chat through ClientSession.call_tool."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from app.services.agent.coaching_agent import CoachingAgent
from app.services.mcp_client import get_mcp_client, load_skills_markdown
from app.services.memory.memory_manager import MemoryManager
from app.services.rag.rag_pipeline import RAGPipeline

logger = logging.getLogger(__name__)

_INTERVIEW_KEYWORDS = frozenset({
    "interview", "behavioral", "behaviour", "star", "question", "practice",
    "mock", "evaluate", "evaluation", "answer", "prepare", "preparation",
    "company", "google", "amazon", "meta", "microsoft", "apple", "netflix",
    "feedback", "role-play", "roleplay", "hiring", "recruiter", "job",
    "weakness", "strength", "competency", "situational",
})
_RESUME_KEYWORDS = frozenset({
    "resume", "cv", "curriculum", "upload", "my background",
})
_COACHING_KEYWORDS = frozenset({
    "stress", "anxiety", "confidence", "motivation", "goal", "habit",
    "feeling", "mood", "wellbeing", "well-being", "career", "growth",
    "mindset", "coach", "coaching",
})


def classify_intent(message: str) -> str:
    """Returns one of: interview | resume | ambiguous | coaching."""
    lower = message.lower()
    tokens = set(lower.split())
    interview_hit = bool(tokens & _INTERVIEW_KEYWORDS)
    resume_hit = bool(tokens & _RESUME_KEYWORDS)
    coaching_hit = bool(tokens & _COACHING_KEYWORDS)
    if resume_hit:
        return "resume"
    if interview_hit and coaching_hit:
        return "ambiguous"
    if interview_hit:
        return "interview"
    return "coaching"


_EVALUATE_KEYWORDS = frozenset({
    "evaluate", "feedback", "score", "rate", "review", "star", "how was", "how did",
})
_QUESTION_KEYWORDS = frozenset({
    "question", "practice", "mock", "ask me", "give me", "generate",
})
_COMPANY_KEYWORDS = frozenset({
    "google", "amazon", "meta", "microsoft", "apple", "netflix", "tesla", "prepare",
    "culture", "values", "news", "hiring",
})
_MEMORY_KEYWORDS = frozenset({
    "remember", "my goal", "i prefer", "i want to", "save", "note that",
})


def select_mcp_tools(
    intent: str,
    message: str,
    *,
    user_id: str,
    company: Optional[str] = None,
) -> List[Tuple[str, Dict[str, Any]]]:
    """
    Keyword planner with SKILLS.md guidance — returns ordered (tool_name, args) pairs.
    LLM-free deterministic fallback (matches sec-mcp-research-analyst pattern).
    """
    _ = load_skills_markdown()  # available for future LLM planner extension
    lower = message.lower()
    tokens = set(lower.split())
    target_company = (company or "").strip() or _extract_company(lower) or "Google"

    if tokens & _EVALUATE_KEYWORDS or "my answer" in lower:
        return [("evaluate_answer", {
            "answer": message,
            "question": "Behavioral interview question",
            "question_type": "general",
        })]

    if tokens & _QUESTION_KEYWORDS:
        return [("generate_question", {
            "company": target_company,
            "user_id": user_id,
            "question_index": 1,
        })]

    if intent == "resume":
        return [("get_user_history", {"user_id": user_id, "history_type": "all"})]

    if tokens & _MEMORY_KEYWORDS:
        return [("save_user_memory", {
            "user_id": user_id,
            "memory_type": "insight",
            "memory_data": {"note": message},
            "confidence": 0.85,
        })]

    if intent == "interview" or tokens & _COMPANY_KEYWORDS:
        plan: List[Tuple[str, Dict[str, Any]]] = []
        if target_company:
            plan.append(("company_research", {"company": target_company}))
        plan.append(("retrieve_context", {
            "query": f"{target_company} behavioral interview values leadership principles",
            "max_results": 5,
        }))
        return plan

    if intent == "ambiguous":
        return [
            ("retrieve_context", {
                "query": f"{target_company} interview preparation behavioral",
                "max_results": 4,
            }),
            ("get_user_history", {"user_id": user_id, "history_type": "all"}),
        ]

    return [
        ("get_user_history", {"user_id": user_id, "history_type": "all"}),
        ("retrieve_context", {
            "query": message[:200] or "behavioral interview coaching",
            "max_results": 3,
        }),
    ]


def _extract_company(text: str) -> Optional[str]:
    for name in ("Google", "Amazon", "Meta", "Microsoft", "Apple", "Netflix", "Tesla"):
        if name.lower() in text:
            return name
    return None


def _format_tool_result(tool_name: str, payload: Dict[str, Any]) -> str:
    if payload.get("error"):
        return f"**{tool_name}** returned an error: {payload['error']}"

    if tool_name == "generate_question":
        q = payload.get("question", "")
        co = payload.get("company", "")
        return f"**Practice question ({co})**\n\n{q}"

    if tool_name == "evaluate_answer":
        ev = payload.get("evaluation") or payload
        score = ev.get("overall_score", payload.get("overall_score", "—"))
        feedback = ev.get("overall_feedback", payload.get("feedback", ""))
        lines = [f"**STAR evaluation** — overall score: **{score}/5**", "", feedback or "_No summary._"]
        for comp in ("situation", "task", "action", "result"):
            block = ev.get(comp)
            if isinstance(block, dict):
                lines.append(f"- **{comp.title()}** ({block.get('score', '—')}/5): {block.get('text', '')[:200]}")
        return "\n".join(lines)

    if tool_name == "retrieve_context":
        docs = payload.get("retrieved_docs") or payload.get("results") or []
        if not docs:
            return "_No matching documents in the knowledge base yet. Upload company guides via /api/documents/upload._"
        chunks = []
        for doc in docs[:3]:
            src = doc.get("filename") or doc.get("source") or "document"
            body = (doc.get("content") or "")[:500]
            chunks.append(f"**[{src}]**\n{body}")
        return "**Retrieved context**\n\n" + "\n\n".join(chunks)

    if tool_name == "company_research":
        insights = payload.get("insights") or []
        if not insights:
            return f"_No live insights found for {payload.get('company', 'the company')}._"
        lines = [f"**Company insights — {payload.get('company', '')}**", ""]
        for item in insights[:4]:
            lines.append(f"- **{item.get('title', 'Insight')}** ({item.get('category', '')}): {item.get('content', '')[:240]}")
        return "\n".join(lines)

    if tool_name == "get_user_history":
        return "**Your profile**\n\n" + _summarize_history(payload)

    if tool_name == "save_user_memory":
        return "_Saved to your coaching memory._"

    return f"**{tool_name}** result:\n```json\n{str(payload)[:1500]}\n```"


def _summarize_history(payload: Dict[str, Any]) -> str:
    parts: List[str] = []
    for key in ("preferences", "goals", "traits", "insights"):
        items = payload.get(key) or []
        if items:
            parts.append(f"**{key.title()}**: {len(items)} item(s) on file.")
    return "\n".join(parts) if parts else "_No stored preferences yet — share your goals during coaching._"


class MCPOrchestrator:
    """Executes chat flows exclusively through MCP ClientSession.call_tool."""

    def __init__(self, rag_pipeline: RAGPipeline, memory_manager: MemoryManager):
        self.rag_pipeline = rag_pipeline
        self.memory_manager = memory_manager
        self.mcp = get_mcp_client()
        self.coaching_agent = CoachingAgent(rag_pipeline, memory_manager)

    async def process_message(
        self,
        user_message: str,
        user_id: str,
        company: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        intent = classify_intent(user_message)
        plan = select_mcp_tools(intent, user_message, user_id=user_id, company=company)
        tool_names = [name for name, _ in plan]

        try:
            results = await self.mcp.call_tools(plan, intent=intent)
            sections = [
                _format_tool_result(r.get("_mcp_tool", tool_names[i]), r)
                for i, r in enumerate(results)
            ]
            response = "\n\n---\n\n".join(sections)

            if intent in ("coaching", "ambiguous", "resume") and len(user_message) > 40:
                coaching = await self.coaching_agent.process_message(
                    user_message=user_message,
                    user_id=user_id,
                    conversation_history=conversation_history,
                )
                coach_text = coaching.get("response", "").strip()
                if coach_text and coach_text not in response:
                    response = f"{response}\n\n---\n\n**Coaching**\n\n{coach_text}"

            return {
                "success": True,
                "response": response,
                "agent_used": "mcp_orchestrator",
                "tools_used": [r.get("_mcp_tool") for r in results],
                "intent": intent,
                "mcp_protocol": True,
                "tool_plan": tool_names,
            }
        except Exception as exc:
            logger.error("MCPOrchestrator error: %s", exc)
            return {
                "success": False,
                "error": str(exc),
                "response": "I could not complete the request via MCP. Please try again.",
                "agent_used": "mcp_orchestrator",
                "tools_used": [],
                "intent": intent,
                "mcp_protocol": True,
            }


def mcp_eval_to_frontend_format(mcp_payload: Dict[str, Any], *, company: str = "") -> Dict[str, Any]:
    """Map MCP evaluate_answer output to the frontend evaluation schema."""
    ev = mcp_payload.get("evaluation") or mcp_payload
    overall = float(ev.get("overall_score", mcp_payload.get("overall_score", 0)))

    star_scores: Dict[str, Any] = {}
    strengths: List[str] = []
    improvements: List[str] = []

    for comp in ("situation", "task", "action", "result"):
        block = ev.get(comp) or {}
        if not isinstance(block, dict):
            continue
        raw = float(block.get("score", 0))
        star_scores[comp.capitalize()] = {
            "score": round(raw * 2, 1),
            "feedback": (block.get("text") or "")[:200],
        }
        strengths.extend(block.get("strengths") or [])
        improvements.extend(block.get("issues") or [])

    improvements.extend(ev.get("improvement_suggestions") or [])

    return {
        "overall_score": round(overall * 2, 1),
        "feedback": ev.get("overall_feedback", mcp_payload.get("feedback", "")),
        "star_scores": star_scores,
        "strengths": strengths[:6],
        "improvement_areas": improvements[:8],
        "company_fit_score": None,
        "company": company,
        "evaluation_source": "mcp_evaluate_answer",
    }
