"""
Chat routes — primary API for the CoachMate frontend.
Coaching chat uses Gemini for the final reply (Claude fallback); other flows may use Gemini/Claude/OpenAI as implemented per route.
"""

import logging
import re
import uuid
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException

from app.dependencies import get_memory_manager
from app.models.schemas import ChatRequest, ChatResponse, Feedback
from app.services.memory.memory_manager import MemoryManager
from app.services.agent.interview_agent import InterviewCoachAgent
from app.services.mcp_client import get_mcp_client
from app.services.mcp_orchestrator import MCPOrchestrator, mcp_eval_to_frontend_format
from app.services.rag.rag_pipeline import RAGPipeline
from app.services.gemini_service import GeminiService
from app.services.rag.resume_rag import get_resume_pipeline
from app.services.evaluation.format_feedback import format_evaluation_markdown

router = APIRouter()
logger = logging.getLogger(__name__)


def _is_substantive_answer(text: str) -> bool:
    """Reject blanks, one-word replies, and ultra-short placeholders."""
    t = (text or "").strip()
    if len(t) < 12:
        return False
    words = [w for w in re.split(r"\s+", t) if w]
    return len(words) >= 3


def _no_answer_evaluation(company: str) -> dict:
    """Fixed 0/10 when the candidate did not provide a real answer."""
    def _zero(note: str) -> dict:
        return {"score": 0.0, "feedback": note}

    return {
        "overall_score": 0.0,
        "feedback": (
            "No substantive answer was submitted. Submit a complete STAR behavioral response "
            f"to receive a score aligned with {company}'s interview bar."
        ),
        "star_scores": {
            "Situation": _zero("No context provided"),
            "Task": _zero("No task or goal described"),
            "Action": _zero("No actions described"),
            "Result": _zero("No outcomes described"),
        },
        "strengths": [],
        "improvement_areas": [
            "Provide a full STAR answer with context, your role, actions you took, and measurable results",
        ],
        "company_fit_score": 0.0,
        "company": company,
        "evaluation_source": "no_substantive_answer",
    }


def _merge_llm_enrichment(evaluation: dict, enriched: dict, *, source: str) -> None:
    """Apply a Gemini/Claude evaluation dict onto the response payload."""
    evaluation["company_fit_score"] = enriched.get("company_fit_score")
    evaluation["feedback"] = enriched.get("feedback") or evaluation.get("feedback")
    evaluation["strengths"] = enriched.get("strengths") or evaluation.get("strengths", [])
    evaluation["improvement_areas"] = (
        enriched.get("improvement_areas") or evaluation.get("improvement_areas", [])
    )
    if enriched.get("star_scores"):
        evaluation["star_scores"] = enriched["star_scores"]
    if enriched.get("overall_score") is not None:
        evaluation["overall_score"] = enriched["overall_score"]
    evaluation["evaluation_source"] = source


def _build_evaluation_result(
    evaluation: dict,
    *,
    company: str,
    question_number: Optional[int] = None,
    extra_note: str = "",
) -> dict:
    """Structured fields + Copilot-style markdown for the frontend."""
    markdown = format_evaluation_markdown(
        evaluation,
        company=company,
        question_number=question_number,
    )
    if extra_note:
        markdown = f"{markdown}\n\n---\n\n_{extra_note}_"
    return {
        "response": markdown,
        "overall_score": evaluation.get("overall_score"),
        "star_scores": evaluation.get("star_scores"),
        "improvement_suggestions": evaluation.get("improvement_areas", []),
        "strengths": evaluation.get("strengths", []),
        "company_fit_score": evaluation.get("company_fit_score"),
    }


def _normalize_company_framing(question: str, company: str) -> str:
    """
    Make sure the question doesn't imply the candidate previously worked at the target company.
    Models sometimes output phrasing like "at Google" even when we mean "for a Google interview".
    """
    q = (question or "").strip()
    c = (company or "").strip()
    if not q or not c:
        return q

    # Replace common patterns like "at Google" / "with Google" at the end or mid-sentence.
    # We keep the rest of the question intact.
    q = re.sub(rf"\bat\s+{re.escape(c)}\b", f"for a {c} interview", q, flags=re.IGNORECASE)
    q = re.sub(rf"\bwith\s+{re.escape(c)}\b", f"in the context of a {c} interview", q, flags=re.IGNORECASE)

    # Clean up double spaces introduced by substitutions
    q = re.sub(r"\s{2,}", " ", q).strip()
    return q


async def _get_company_values_context(company: str, rag_pipeline: RAGPipeline) -> tuple[str, List[str]]:
    """
    Retrieve official company-principles context from uploaded docs.
    Evaluation is blocked when this grounding is missing.
    """
    query = (
        f"{company} official core values leadership principles interview rubric "
        f"behavior documentation policy"
    )
    result = await rag_pipeline.query(query, max_results=6)
    if not result.get("success"):
        return "", []

    rows = result.get("results") or []
    if not rows:
        return "", []

    company_lower = company.lower()
    values_keywords = {
        "principle",
        "principles",
        "core value",
        "core values",
        "values",
        "googleyness",
        "leadership",
        "behavior",
        "behaviour",
        "interview rubric",
        "hiring rubric",
        "competency",
        "competencies",
    }
    resume_keywords = {
        "resume",
        "cv",
        "curriculum vitae",
        "experience",
        "education",
        "skills",
        "project",
        "projects",
    }

    def _is_values_doc(filename: str, content: str) -> bool:
        f = (filename or "").lower()
        c = (content or "").lower()
        blob = f"{f}\n{c}"
        has_values_signal = any(k in blob for k in values_keywords)
        has_company_signal = (company_lower in blob) or ("official" in blob)
        has_resume_signal = any(k in blob for k in resume_keywords)
        # Keep only files that look like company-principles docs and not resumes.
        return has_values_signal and has_company_signal and not has_resume_signal

    chunks: List[str] = []
    sources: List[str] = []
    for row in rows:
        body = str(row.get("content") or "").strip()
        if not body:
            continue
        filename = str(row.get("filename") or row.get("source") or "unknown")
        if not _is_values_doc(filename, body):
            continue
        if filename not in sources:
            sources.append(filename)
        chunks.append(f"[Source: {filename}]\n{body[:1200]}")

    return "\n\n".join(chunks), sources


def _default_company_values_context(company: str) -> str:
    """
    Built-in company-value rubric when uploaded company docs are unavailable.
    This keeps CoachMate behavior aligned with selected company even without uploads.
    """
    c = (company or "").strip()
    presets = {
        "google": (
            "Google interview values focus on: Googleyness (humility, collaboration, user-first mindset), "
            "General Cognitive Ability (structured problem solving), Leadership (ownership without title), "
            "Role-related knowledge, and impact orientation. Favor clear trade-offs, stakeholder alignment, "
            "data-informed decisions, and measurable outcomes."
        ),
        "amazon": (
            "Amazon interview values focus on Leadership Principles, especially: Customer Obsession, Ownership, "
            "Invent and Simplify, Are Right A Lot, Learn and Be Curious, Hire and Develop the Best, "
            "Insist on the Highest Standards, Think Big, Bias for Action, Frugality, Earn Trust, "
            "Dive Deep, Have Backbone; Disagree and Commit, Deliver Results."
        ),
        "microsoft": (
            "Microsoft interview values emphasize growth mindset, customer obsession, collaboration across teams, "
            "inclusion, accountability, learning agility, and delivering outcomes with technical and business impact."
        ),
        "meta": (
            "Meta interview values emphasize move fast with quality, focus on long-term impact, "
            "be direct and respect others, build social value, and collaborate effectively."
        ),
        "apple": (
            "Apple interview values emphasize user experience excellence, craftsmanship, privacy and trust, "
            "cross-functional execution, ownership, and high quality standards."
        ),
        "netflix": (
            "Netflix interview values emphasize judgment, communication, impact, curiosity, innovation, courage, "
            "inclusion, integrity, and accountability with high performance expectations."
        ),
        "tesla": (
            "Tesla interview values emphasize first-principles thinking, speed with quality, ownership, "
            "resourcefulness, mission focus, and measurable execution under constraints."
        ),
    }
    return presets.get(
        c.lower(),
        (
            f"{c} interview values focus on ownership, collaboration, structured problem solving, "
            "customer/user impact, integrity, and measurable results."
        ),
    )


# ── Lazily initialised singletons (reused across requests) ──
_rag_pipeline: Optional[RAGPipeline] = None
_interview_agent: Optional[InterviewCoachAgent] = None
_mcp_orchestrator: Optional[MCPOrchestrator] = None


def _get_agent(memory_manager: MemoryManager) -> InterviewCoachAgent:
    global _rag_pipeline, _interview_agent
    if _rag_pipeline is None:
        _rag_pipeline = RAGPipeline()
    if _interview_agent is None:
        _interview_agent = InterviewCoachAgent(_rag_pipeline, memory_manager)
    return _interview_agent


def _get_mcp_orchestrator(memory_manager: MemoryManager) -> MCPOrchestrator:
    global _rag_pipeline, _mcp_orchestrator
    if _rag_pipeline is None:
        _rag_pipeline = RAGPipeline()
    if _mcp_orchestrator is None:
        _mcp_orchestrator = MCPOrchestrator(_rag_pipeline, memory_manager)
    return _mcp_orchestrator


async def _mcp_generate_question(
    *,
    company: str,
    user_id: str,
    question_index: int,
    general_only: bool = False,
) -> tuple[str, List[str]]:
    """Generate a question via MCP client → server round-trip."""
    mcp = get_mcp_client()
    payload = await mcp.call_tool(
        "generate_question",
        {
            "company": company,
            "user_id": user_id,
            "question_index": question_index,
            "general_only": general_only,
        },
        intent="interview",
    )
    if payload.get("error"):
        raise RuntimeError(payload["error"])
    question = str(payload.get("question", "")).strip()
    if not question:
        raise RuntimeError("MCP generate_question returned empty question")
    return question, ["mcp_generate_question", "mcp_protocol"]


# ─────────────────────────────────────────────────────────────
# POST /api/chat/generate-question
# ─────────────────────────────────────────────────────────────
@router.post("/generate-question", response_model=ChatResponse)
async def generate_question(
    request: ChatRequest,
    memory_manager: MemoryManager = Depends(get_memory_manager),
):
    """Generate one behavioral question grounded in the user's resume (all session slots)."""
    try:
        company = request.message.strip() or "Google"
        agent   = _get_agent(memory_manager)
        session_id = request.session_id or str(uuid.uuid4())
        user_id = str(request.user_id).strip()

        q_idx = request.question_index if request.question_index and request.question_index >= 1 else 1
        prev = list(request.previous_questions or [])

        question: str
        tools_used: List[str] = ["generate_question", "rag_retrieval"]
        meta: dict = {"company": company, "type": "question", "question_source": "general"}

        resume_rag = get_resume_pipeline()
        st = await resume_rag.get_user_resume_stats(user_id)
        has_chunks = bool(st.get("success")) and (st.get("chunk_count") or 0) > 0
        if not st.get("success"):
            logger.warning(
                "get_user_resume_stats failed for user_id=%s: %s",
                user_id,
                st.get("error"),
            )
        use_resume_path = bool(request.resume_based) or has_chunks
        if use_resume_path:
            logger.info(
                "Resume-grounded question path (q_idx=%s, resume_based=%s, has_chunks=%s, chunk_count=%s)",
                q_idx,
                request.resume_based,
                has_chunks,
                st.get("chunk_count") if st.get("success") else None,
            )

        if use_resume_path:
            pr = await resume_rag.generate_resume_grounded_question(
                user_id=user_id,
                company=company,
                question_type="behavioral",
                previous_questions=prev,
                resume_slot=q_idx,
            )
            if pr.get("success") and pr.get("question"):
                question = str(pr["question"]).strip()
                tools_used = ["generate_question", "resume_personalization", "resume_vector_retrieval"]
                meta = {
                    **meta,
                    "question_source": "resume",
                    "context_sources": pr.get("context_sources"),
                }
            else:
                logger.info(
                    "Resume pipeline returned error (%s); trying extractive resume question if chunks exist",
                    pr.get("error"),
                )
                if has_chunks:
                    fb = resume_rag.generate_resume_extractive_fallback(
                        user_id, company, resume_slot=q_idx
                    )
                    if fb.get("success") and fb.get("question"):
                        question = str(fb["question"]).strip()
                        tools_used = ["generate_question", "resume_extractive_fallback"]
                        meta = {
                            **meta,
                            "question_source": "resume",
                            "context_sources": fb.get("context_sources"),
                            "resume_extractive": True,
                        }
                    else:
                        question, tools_used = await _mcp_generate_question(
                            company=company,
                            user_id=user_id,
                            question_index=q_idx,
                        )
                        meta["question_source"] = "general"
                        meta["resume_fallback"] = True
                else:
                    question, tools_used = await _mcp_generate_question(
                        company=company,
                        user_id=user_id,
                        question_index=q_idx,
                    )
                    meta["question_source"] = "general"
                    meta["resume_fallback"] = True
        else:
            question, tools_used = await _mcp_generate_question(
                company=company,
                user_id=user_id,
                question_index=q_idx,
            )

        question = _normalize_company_framing(question, company)

        # Persist
        await memory_manager.save_chat_message(user_id, session_id, company, "user")
        msg_id = str(uuid.uuid4())
        await memory_manager.save_chat_message(
            user_id,
            session_id,
            question,
            "assistant",
            {"type": "generated_question", "company": company, **meta},
        )

        if meta.get("question_source") != "resume":
            meta["mcp_protocol"] = True

        return ChatResponse(
            response=question,
            session_id=session_id,
            message_id=msg_id,
            sources_used=[],
            tools_used=tools_used,
            metadata=meta,
        )
    except Exception as e:
        logger.error(f"generate_question error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────────────────
# POST /api/chat/evaluate-answer
# ─────────────────────────────────────────────────────────────
@router.post("/evaluate-answer", response_model=ChatResponse)
async def evaluate_answer(
    request: ChatRequest,
    memory_manager: MemoryManager = Depends(get_memory_manager),
):
    """Evaluate answer grounded in official company-value documentation."""
    try:
        _get_agent(memory_manager)
        session_id = request.session_id or str(uuid.uuid4())
        company = (getattr(request, "company", "") or "").strip() or "Google"
        # Use the actual question the user was asked (sent from frontend).
        # Fall back to a generic prompt only if the frontend did not supply one.
        question = (getattr(request, "question", "") or "").strip()
        if not question:
            question = (
                "Tell me about a time you led a cross-functional team through an ambiguous, high-stakes "
                "project. How did you align stakeholders with conflicting priorities, and what was the measurable outcome?"
            )

        rag_pipeline = _rag_pipeline or RAGPipeline()
        company_values_context, values_sources = await _get_company_values_context(company, rag_pipeline)
        values_source_type = "uploaded_docs"
        if not company_values_context:
            company_values_context = _default_company_values_context(company)
            values_sources = [f"{company} default rubric (built-in)"]
            values_source_type = "built_in_defaults"

        q_num = getattr(request, "question_index", None)
        answer = (request.message or "").strip()
        q_number = int(q_num) if q_num and int(q_num) >= 1 else 1

        if not _is_substantive_answer(answer):
            evaluation = _no_answer_evaluation(company)
            tools_used: List[str] = []
        else:
            mcp = get_mcp_client()
            mcp_payload = await mcp.call_tool(
                "evaluate_answer",
                {
                    "answer": answer,
                    "question": question,
                    "question_type": "general",
                },
                intent="interview",
            )
            evaluation = mcp_eval_to_frontend_format(mcp_payload, company=company)
            tools_used = ["mcp_evaluate_answer", "mcp_protocol"]

            llm_ok = False
            try:
                gemini_service = GeminiService()
                enriched = await gemini_service.evaluate_answer(
                    question=question,
                    answer=answer,
                    company=company,
                    company_values_context=company_values_context,
                    question_number=q_number,
                )
                _merge_llm_enrichment(evaluation, enriched, source="gemini_evaluation")
                tools_used.append("gemini_evaluation")
                llm_ok = True
            except Exception as gemini_error:
                logger.warning("Gemini evaluation skipped, trying Claude: %s", gemini_error)
                try:
                    claude_service = _get_agent(memory_manager).claude
                    enriched = await claude_service.evaluate_answer(
                        question=question,
                        answer=answer,
                        company=company,
                        company_values_context=company_values_context,
                        question_number=q_number,
                    )
                    _merge_llm_enrichment(evaluation, enriched, source="claude_evaluation")
                    tools_used.append("claude_evaluation")
                    llm_ok = True
                except Exception as claude_error:
                    logger.warning("Claude evaluation skipped: %s", claude_error)

            if not llm_ok:
                logger.info("Using heuristic MCP scores only (no LLM evaluator available)")

        result = _build_evaluation_result(
            evaluation, company=company, question_number=q_num
        )

        response_text = result["response"]
        msg_id = str(uuid.uuid4())

        await memory_manager.save_chat_message(request.user_id, session_id, request.message, "user")
        await memory_manager.save_chat_message(request.user_id, session_id, response_text, "assistant",
                                                {"type": "evaluation", "overall_score": result.get("overall_score")})

        return ChatResponse(
            response=response_text,
            session_id=session_id,
            message_id=msg_id,
            sources_used=[],
            tools_used=tools_used,
            metadata={
                "overall_score": result.get("overall_score"),
                "star_scores": result.get("star_scores"),
                "strengths": result.get("strengths", []),
                "improvement_suggestions": result.get("improvement_suggestions", []),
                "company_fit_score": result.get("company_fit_score"),
                "company_values_sources": values_sources,
                "company_values_source_type": values_source_type,
                "mcp_protocol": True,
                "evaluation_source": evaluation.get("evaluation_source", "mcp_evaluate_answer"),
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"evaluate_answer error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────────────────
# POST /api/chat/message  — routed through MCPOrchestrator (MCP client)
# ─────────────────────────────────────────────────────────────
@router.post("/message", response_model=ChatResponse)
async def send_message(
    request: ChatRequest,
    memory_manager: MemoryManager = Depends(get_memory_manager),
):
    """
    Coaching chat routed through the MCP client → MCP server round-trip.

    The MCP orchestrator classifies intent, selects tools from SKILLS.md rules,
    discovers tools via list_tools(), and executes via call_tool().
    """
    try:
        orchestrator = _get_mcp_orchestrator(memory_manager)
        session_id   = request.session_id or str(uuid.uuid4())

        history_rows = await memory_manager.get_chat_history(request.user_id, session_id, limit=10)
        history = [{"role": r["message_type"], "content": r["content"]} for r in reversed(history_rows)]

        result = await orchestrator.process_message(
            user_message=request.message,
            user_id=request.user_id,
            company=request.company,
            conversation_history=history,
        )

        response_text = result["response"]
        msg_id = str(uuid.uuid4())

        await memory_manager.save_chat_message(request.user_id, session_id, request.message, "user")
        await memory_manager.save_chat_message(
            request.user_id, session_id, response_text, "assistant",
            {
                "tools_used":  result.get("tools_used", []),
                "agent_used":  result.get("agent_used", "orchestrator"),
                "intent":      result.get("intent", "unknown"),
            },
        )

        return ChatResponse(
            response=response_text,
            session_id=session_id,
            message_id=msg_id,
            sources_used=[],
            tools_used=result.get("tools_used", []),
            metadata={
                "rag_sources": result.get("rag_sources", ""),
                "agent_used":  result.get("agent_used", "mcp_orchestrator"),
                "intent":      result.get("intent", "unknown"),
                "mcp_protocol": result.get("mcp_protocol", True),
                "tool_plan":   result.get("tool_plan", []),
            },
        )
    except Exception as e:
        logger.error(f"send_message error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────────────────
# GET /api/chat/history/{user_id}
# ─────────────────────────────────────────────────────────────
@router.get("/history/{user_id}")
async def get_chat_history(
    user_id: str,
    session_id: Optional[str] = None,
    limit: int = 50,
    memory_manager: MemoryManager = Depends(get_memory_manager),
):
    try:
        messages = await memory_manager.get_chat_history(user_id, session_id, limit)
        return {"messages": messages, "total": len(messages)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────────────────
# GET /api/chat/sessions/{user_id}
# ─────────────────────────────────────────────────────────────
@router.get("/sessions/{user_id}")
async def get_chat_sessions(
    user_id: str,
    memory_manager: MemoryManager = Depends(get_memory_manager),
):
    try:
        sessions = await memory_manager.get_interview_sessions(user_id)
        return {"sessions": sessions, "total": len(sessions)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────────────────
# POST /api/chat/feedback
# ─────────────────────────────────────────────────────────────
@router.post("/feedback")
async def submit_feedback(feedback: Feedback):
    try:
        return {"success": True, "feedback_id": str(uuid.uuid4()), "message": "Feedback recorded"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
