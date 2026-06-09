"""
InterviewCoachAgent — plans and runs coaching tools; final reply uses Gemini (Claude fallback).
"""

import logging
from typing import Any, Dict, List, Optional

from app.services.claude_service import ClaudeService
from app.services.gemini_service import GeminiService
from app.services.openai_service import OpenAIService
from app.services.agent.interview_planner import InterviewPlanner, InterviewExecutionPlan
from app.services.agent.tools.interview_tools import (
    GenerateQuestionTool, EvaluateAnswerTool, RewriteAnswerTool, RetrieveExamplesTool,
)
from app.services.rag.rag_pipeline import RAGPipeline
from app.services.memory.memory_manager import MemoryManager

logger = logging.getLogger(__name__)


class InterviewCoachAgent:
    """Plans and executes tools, then generates the final reply with Gemini (Claude fallback)."""

    def __init__(self, rag_pipeline: RAGPipeline, memory_manager: MemoryManager):
        self.rag_pipeline    = rag_pipeline
        self.memory_manager  = memory_manager
        self.gemini          = GeminiService()
        self.claude          = ClaudeService()
        self.planner         = InterviewPlanner()

        self.tools = {
            # Pass rag_pipeline so GenerateQuestionTool can ground questions in the KB
            "generate_question":  GenerateQuestionTool(rag_pipeline),
            "evaluate_answer":    EvaluateAnswerTool(),
            "rewrite_answer":     RewriteAnswerTool(),
            "retrieve_examples":  RetrieveExamplesTool(rag_pipeline),
        }

    # ──────────────────────────────────────────────────────────
    # Main entry point
    # ──────────────────────────────────────────────────────────
    async def process_message(
        self,
        user_message: str,
        user_id: str,
        company: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        try:
            # 1. RAG — retrieve company-specific context (enriched with company when provided)
            rag_context = await self._retrieve_rag_context(user_message, company)

            # 2. Memory — get user history
            user_memory = await self.memory_manager.get_user_context_string(user_id)

            # 3. Execution plan
            plan = await self.planner.create_plan(
                user_query=user_message,
                user_id=user_id,
                company=company,
                conversation_context=conversation_history,
            )
            logger.info(f"Plan created: {[s.tool_name for s in plan.steps]}")

            # 4. Execute tools
            execution_results = await self._execute_plan(plan, user_id)

            # 5. Build context block for the LLM
            tool_context = self._build_tool_context(execution_results)
            memory_for_llm = (
                f"{user_memory}\n\nTool Results:\n{tool_context}" if tool_context else user_memory
            )

            # 6. Generate final response via Gemini, fallback Claude
            try:
                response_text = await self.gemini.coach_chat(
                    user_message=user_message,
                    conversation_history=conversation_history,
                    rag_context=rag_context,
                    user_memory=memory_for_llm,
                )
            except Exception as gemini_err:
                logger.warning("Gemini coach_chat failed, using Claude: %s", gemini_err)
                response_text = await self.claude.coach_chat(
                    user_message=user_message,
                    conversation_history=conversation_history,
                    rag_context=rag_context,
                    user_memory=memory_for_llm,
                )

            return {
                "success": True,
                "response": response_text,
                "tools_used": [s.tool_name for s in plan.steps],
                "rag_sources": rag_context[:500] if rag_context else "",
                "execution_results": execution_results,
            }

        except Exception as e:
            logger.error(f"InterviewCoachAgent.process_message error: {e}")
            return {
                "success": False,
                "error": str(e),
                "response": "I encountered an error. Please try again.",
                "tools_used": [],
            }

    # ──────────────────────────────────────────────────────────
    # Question generation (direct — used by /generate-question)
    # ──────────────────────────────────────────────────────────
    _STATIC_QUESTION_TEMPLATES = (
        "Tell me about a time you drove alignment across teams or influenced stakeholders without direct authority at {c}. What was at stake, what did you do, and what was the outcome?",
        "Describe a conflict or strong disagreement you navigated at {c}. How did you handle it, and what changed as a result?",
        "Tell me about a mistake, missed deadline, or project that did not go as planned at {c}. What did you learn and how did you recover?",
        "Describe a situation with unclear requirements, competing priorities, or a tight deadline at {c}. How did you decide what to do first and what did you deliver?",
        "Tell me about a time you delivered measurable impact for users, customers, or the business at {c}. What metrics or outcomes can you point to?",
    )

    @classmethod
    def _static_interview_question(cls, company: str, question_index: int = 1) -> str:
        """Last-resort question if all LLM providers fail — rotates by slot in session."""
        idx = max(0, min(question_index - 1, len(cls._STATIC_QUESTION_TEMPLATES) - 1))
        return cls._STATIC_QUESTION_TEMPLATES[idx].format(c=company)

    @staticmethod
    def _session_question_instructions(
        question_index: int,
        total_in_session: int = 5,
        previous_questions: Optional[List[str]] = None,
    ) -> str:
        """Prompt block so each API call asks for a genuinely different question."""
        prev = previous_questions or []
        competencies = [
            "leadership, ownership, or driving alignment across teams",
            "interpersonal conflict, disagreement, or influencing without authority",
            "failure, mistake, tough feedback, or learning from a setback",
            "ambiguity, prioritization, trade-offs, or delivery under constraints",
            "measurable business or customer impact, scale, or execution quality",
        ]
        ci = max(0, min(question_index - 1, len(competencies) - 1))
        lines = [
            f"This is behavioral question #{question_index} of {total_in_session} in the SAME practice session.",
            "Generate ONE new question only. It must NOT repeat, rephrase, or overlap the themes of any prior question in this session.",
            f"Primary competency to emphasize: {competencies[ci]}.",
        ]
        if prev:
            lines.append("Questions already used in this session (avoid similar scenarios or wording):")
            for i, text in enumerate(prev, start=1):
                short = (text.strip()[:320] + "…") if len(text.strip()) > 320 else text.strip()
                lines.append(f"  {i}. {short}")
        return "\n".join(lines)

    async def generate_general_behavioral_question(
        self,
        company: str,
        user_id: str,
        question_index: int,
        previous_questions: Optional[List[str]] = None,
    ) -> str:
        """
        Step 2 only (questions 3–5): standard behavioral questions with no resume text, no user
        embeddings, and no RAG retrieval — fully separate from resume-grounded generation.
        """
        return await self.generate_question(
            company=company,
            user_id=user_id,
            question_index=question_index,
            previous_questions=previous_questions,
            general_behavioral_only=True,
        )

    async def generate_question(
        self,
        company: str,
        user_id: str,
        question_index: int = 1,
        previous_questions: Optional[List[str]] = None,
        general_behavioral_only: bool = False,
    ) -> str:
        """Company-scoped question: Gemini → Claude → OpenAI → static fallback."""
        prev = list(previous_questions or [])
        session_ctx = self._session_question_instructions(question_index, 5, prev)
        # Step 2 / general slots: no company KB RAG and no resume pipeline (handled only in ResumeRAGPipeline)
        if general_behavioral_only:
            rag_context: Optional[str] = None
        else:
            rag_context = await self._retrieve_rag_context(
                f"{company} behavioral interview questions culture values", company
            )
        try:
            q = await self.gemini.generate_single_question(
                company,
                rag_context=rag_context or None,
                session_context=session_ctx,
                general_behavioral_only=general_behavioral_only,
            )
            if q and q.strip():
                return q.strip()
        except Exception as e:
            logger.warning("Gemini generate_single_question failed: %s", e)
        try:
            q = await self.claude.generate_single_question(
                company,
                rag_context=rag_context or None,
                session_context=session_ctx,
                general_behavioral_only=general_behavioral_only,
            )
            if q and q.strip():
                return q.strip()
        except Exception as e:
            logger.warning("Claude generate_single_question failed: %s", e)
        try:
            oai = OpenAIService()
            q = await oai.generate_single_question(
                company,
                rag_context=rag_context or None,
                session_context=session_ctx,
                general_behavioral_only=general_behavioral_only,
            )
            if q and q.strip():
                return q.strip()
        except Exception as e:
            logger.warning("OpenAI generate_single_question failed: %s", e)
        logger.warning("All LLM question providers failed; using static question for %s", company)
        return self._static_interview_question(company, question_index)

    # ──────────────────────────────────────────────────────────
    # Answer evaluation (direct — used by /evaluate-answer)
    # ──────────────────────────────────────────────────────────
    async def evaluate_answer(self, answer: str, user_id: str, company: str = "", question: str = "") -> Dict[str, Any]:
        """Evaluate a STAR answer using both local AnswerEvaluator and Claude."""
        from app.services.interview.answer_evaluator import AnswerEvaluator
        local_eval = AnswerEvaluator().evaluate_answer(answer, "general")

        # Format local STAR scores for Claude context
        star_context = (
            f"Local STAR Analysis — S:{local_eval.situation.score}/5 "
            f"T:{local_eval.task.score}/5 A:{local_eval.action.score}/5 "
            f"R:{local_eval.result.score}/5 | Issues: "
            + "; ".join(local_eval.improvement_suggestions[:3])
        )

        # Get Claude's rich evaluation
        claude_eval = await self.claude.evaluate_answer(
            question=question or "Behavioral interview question",
            answer=answer,
            company=company or "the target company",
            company_values_context="No official company-values context provided for this fallback path.",
        )

        # Merge: prefer Claude's narrative, keep local STAR scores
        merged = {
            "response": self._format_evaluation_response(local_eval, claude_eval),
            "star_scores": {
                "Situation": local_eval.situation.score,
                "Task":      local_eval.task.score,
                "Action":    local_eval.action.score,
                "Result":    local_eval.result.score,
            },
            "overall_score": local_eval.overall_score,
            "claude_evaluation": claude_eval,
            "improvement_suggestions": local_eval.improvement_suggestions,
        }

        # Save insight to memory
        await self.memory_manager.save_insight(
            user_id,
            f"Interview practice for {company}: score {local_eval.overall_score:.1f}/5",
        )
        return merged

    # ──────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────
    async def _retrieve_rag_context(self, query: str, company: Optional[str] = None) -> str:
        try:
            enriched_parts = [query.strip()]
            if company:
                enriched_parts.append(
                    f"{company} behavioral interview culture values leadership STAR examples"
                )
            enriched_query = " ".join(p for p in enriched_parts if p)
            result = await self.rag_pipeline.query(query_text=enriched_query, max_results=5)
            rows = result.get("results") or []
            if result.get("success") and rows:
                snippets = [r["content"][:900] for r in rows[:5]]
                return "\n---\n".join(snippets)
        except Exception as e:
            logger.warning(f"RAG retrieval failed: {e}")
        return ""

    async def _execute_plan(self, plan: InterviewExecutionPlan, user_id: str) -> Dict[str, Any]:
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

    def _build_tool_context(self, execution_results: Dict[str, Any]) -> str:
        parts = []
        for tool, result in execution_results.items():
            if result.get("success") and result.get("data"):
                parts.append(f"[{tool}]: {str(result['data'])[:400]}")
        return "\n".join(parts)

    def _format_evaluation_response(self, local_eval, claude_eval: Dict[str, Any]) -> str:
        lines = [
            f"**Overall Score: {local_eval.overall_score:.1f}/5**",
            "",
            f"**Situation:** {local_eval.situation.score}/5",
            f"**Task:** {local_eval.task.score}/5",
            f"**Action:** {local_eval.action.score}/5",
            f"**Result:** {local_eval.result.score}/5",
            "",
        ]
        if claude_eval.get("feedback"):
            lines += ["**Feedback:**", claude_eval["feedback"], ""]
        if claude_eval.get("strengths"):
            lines += ["**Strengths:**"] + [f"- {s}" for s in claude_eval["strengths"]] + [""]
        if claude_eval.get("improvement_areas"):
            lines += ["**Areas to Improve:**"] + [f"- {a}" for a in claude_eval["improvement_areas"]]
        return "\n".join(lines)

    def get_available_tools(self) -> List[str]:
        return list(self.tools.keys())
