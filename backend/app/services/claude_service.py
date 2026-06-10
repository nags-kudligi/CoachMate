"""
Claude API service — primary LLM for question generation, evaluation, and final assessment.
Uses the current Anthropic Messages API (messages.create).
"""

import anthropic
import json
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
from app.core.config import settings

logger = logging.getLogger(__name__)


class ClaudeService:
    """Service for interacting with Claude API via the Messages endpoint."""

    def __init__(self):
        self.client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self.model = settings.claude_model  # from .env

    # ────────────────────────────────────────────────────────────────
    # Internal helper
    # ────────────────────────────────────────────────────────────────
    def _chat(self, system: str, user: str, max_tokens: int = 2000, temperature: float = 0.7) -> str:
        """Single-turn Messages call; returns the text content."""
        response = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return response.content[0].text.strip()

    # ────────────────────────────────────────────────────────────────
    # Question generation
    # ────────────────────────────────────────────────────────────────
    async def generate_interview_questions(
        self,
        company: str,
        num_questions: int = 5,
        rag_context: Optional[str] = None,
        session_context: Optional[str] = None,
        general_behavioral_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """Generate company-specific behavioral questions using Claude + optional RAG context."""
        if general_behavioral_only:
            rag_context = None
        context_section = f"\n\nCompany Knowledge Base Context:\n{rag_context}\n" if rag_context else ""
        session_section = f"\n\nSESSION / VARIETY (follow strictly):\n{session_context}\n" if session_context else ""
        general_only_section = ""
        if general_behavioral_only:
            general_only_section = (
                "\nCRITICAL — general behavioral slot (no resume): Ask a standard behavioral question any "
                "candidate could answer. Do NOT reference or assume a specific resume, employer, degree, "
                f"project, or skill. Keep the scenario universal while still fitting {company} interviews. "
                f"Treat {company} as the interview target only, not as the candidate's past employer.\n"
            )

        system = (
            f"You are an expert behavioral interview coach for {company}. "
            "You generate realistic, company-specific behavioral questions that reflect "
            "the company's culture, values, and known interview patterns. "
            "You ALWAYS respond with valid JSON only — no markdown fences, no extra text."
        )

        user = f"""Generate exactly {num_questions} behavioral interview questions for {company}.
{context_section}{session_section}{general_only_section}
Requirements:
1. Each question starts with "Tell me about a time when…" or similar STAR-method opener
2. Reflect {company}'s culture and values (e.g. leadership principles, Googleyness, etc.)
3. Cover different competencies: leadership, problem-solving, collaboration, innovation, results
4. Require STAR method answers
5. Treat {company} as the target interview context, not as the candidate's past employer. Avoid phrasing like "at {company}" unless the supplied context explicitly says they worked there. Prefer wording like "for a {company} interview" or "in the context of interviewing at {company}"

Return ONLY a JSON array:
[
  {{
    "question": "Tell me about a time when…",
    "category": "leadership",
    "focus_area": "What specific competency this tests",
    "company_values": ["value1", "value2"]
  }}
]"""

        try:
            raw = self._chat(system, user, max_tokens=2000, temperature=0.7)
            # Strip accidental markdown fences
            raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            questions = json.loads(raw)
            if not isinstance(questions, list):
                raise ValueError("Response is not a JSON array")
            for i, q in enumerate(questions):
                q["question_number"] = i + 1
                q["company"] = company
                q["generated_at"] = datetime.utcnow().isoformat()
            return questions
        except Exception as e:
            logger.error(f"generate_interview_questions failed for {company}: {e}")
            raise

    # ────────────────────────────────────────────────────────────────
    # Single question (used by chat route)
    # ────────────────────────────────────────────────────────────────
    async def generate_single_question(
        self,
        company: str,
        rag_context: Optional[str] = None,
        session_context: Optional[str] = None,
        general_behavioral_only: bool = False,
    ) -> str:
        """Return a single behavioral question string."""
        questions = await self.generate_interview_questions(
            company,
            num_questions=1,
            rag_context=rag_context,
            session_context=session_context,
            general_behavioral_only=general_behavioral_only,
        )
        return (
            questions[0]["question"]
            if questions
            else f"Tell me about a time you demonstrated leadership in a situation relevant to a {company} interview."
        )

    # ────────────────────────────────────────────────────────────────
    # Answer evaluation
    # ────────────────────────────────────────────────────────────────
    async def evaluate_answer(
        self,
        question: str,
        answer: str,
        company: str,
        company_values_context: str,
        question_number: int = 1,
        total_questions: int = 5,
    ) -> Dict[str, Any]:
        """Evaluate a STAR answer using Claude. Returns structured evaluation dict."""
        if not company_values_context or not company_values_context.strip():
            raise ValueError("company_values_context is required for evaluation")
        system = (
            f"You are an expert behavioral interview evaluator for {company}. "
            "You evaluate answers rigorously using the STAR framework. "
            "You ALWAYS respond with valid JSON only — no markdown, no extra text."
        )

        user = f"""Evaluate this answer for Question {question_number}/{total_questions}:

Question: {question}
Answer: {answer}

Official {company} core values / principles context (sole rubric source):
{company_values_context}

MANDATORY:
- Evaluate based on the official values/principles context above.
- Tie strengths and improvement areas to that context (name the relevant value/principle in feedback).
- If the answer is empty, a placeholder, or lacks a real behavioral example, set overall_score and all STAR scores to 0.
- If the answer cannot be judged against the provided context, state that explicitly in feedback.

Return ONLY this JSON:
{{
  "star_scores": {{
    "Situation": {{"score": 8, "feedback": "Specific feedback"}},
    "Task": {{"score": 7, "feedback": "Specific feedback"}},
    "Action": {{"score": 9, "feedback": "Specific feedback"}},
    "Result": {{"score": 6, "feedback": "Specific feedback"}}
  }},
  "overall_score": 7.5,
  "strengths": ["strength1", "strength2"],
  "improvement_areas": ["area1", "area2"],
  "company_fit_score": 8,
  "feedback": "Comprehensive feedback referencing {company} values and expectations"
}}

Scoring: each STAR component 1-10, overall = average, company_fit 1-10."""

        try:
            raw = self._chat(system, user, max_tokens=1500, temperature=0.3)
            raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            evaluation = json.loads(raw)
            evaluation["question_number"] = question_number
            evaluation["company"] = company
            evaluation["evaluated_at"] = datetime.utcnow().isoformat()
            return evaluation
        except Exception as e:
            logger.error(f"evaluate_answer failed: {e}")
            raise

    # ────────────────────────────────────────────────────────────────
    # Final assessment
    # ────────────────────────────────────────────────────────────────
    async def generate_final_assessment(
        self,
        company: str,
        all_evaluations: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Generate a holistic final assessment after all questions."""
        if not all_evaluations:
            raise ValueError("No evaluations provided")

        avg_overall = sum(e.get("overall_score", 0) for e in all_evaluations) / len(all_evaluations)
        avg_fit = sum(e.get("company_fit_score", 0) for e in all_evaluations) / len(all_evaluations)

        summary_lines = [
            f"Q{i+1}: {e.get('overall_score', 0)}/10 — {e.get('feedback', '')[:100]}"
            for i, e in enumerate(all_evaluations)
        ]

        system = (
            f"You are an expert behavioral interview coach for {company}. "
            "You provide actionable, personalised final assessments. "
            "You ALWAYS respond with valid JSON only."
        )

        user = f"""Generate a final assessment for a candidate who completed a {company} behavioral interview.

Average Score: {avg_overall:.1f}/10
Average Company Fit: {avg_fit:.1f}/10
Question Summaries:
{chr(10).join(summary_lines)}

Return ONLY this JSON:
{{
  "final_score": {avg_overall:.1f},
  "performance_level": "Strong/Good/Average/Needs Improvement",
  "key_strengths": ["strength1", "strength2", "strength3"],
  "improvement_areas": ["area1", "area2", "area3"],
  "company_readiness": "Specific {company} readiness statement",
  "personalized_recommendations": [
    "Specific recommendation 1",
    "Specific recommendation 2",
    "Specific recommendation 3"
  ],
  "next_steps": ["Actionable step 1", "Actionable step 2"],
  "overall_feedback": "Comprehensive summary tailored to {company}"
}}"""

        try:
            raw = self._chat(system, user, max_tokens=2000, temperature=0.3)
            raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            assessment = json.loads(raw)
            assessment["company"] = company
            assessment["total_questions"] = len(all_evaluations)
            assessment["assessed_at"] = datetime.utcnow().isoformat()
            return assessment
        except Exception as e:
            logger.error(f"generate_final_assessment failed: {e}")
            raise

    # ────────────────────────────────────────────────────────────────
    # Coach chat (general)
    # ────────────────────────────────────────────────────────────────
    async def coach_chat(
        self,
        user_message: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        rag_context: Optional[str] = None,
        user_memory: Optional[str] = None,
    ) -> str:
        """General coaching conversation with optional RAG context and memory."""
        context_parts = []
        if rag_context:
            context_parts.append(f"Relevant Knowledge Base:\n{rag_context}")
        if user_memory:
            context_parts.append(f"User History & Preferences:\n{user_memory}")

        system = """You are CoachMate — an expert behavioral interview coach helping candidates
prepare for interviews at top tech companies (Google, Amazon, Microsoft, Meta, Apple, etc.).

Your expertise:
- STAR method (Situation, Task, Action, Result)
- Company-specific interview patterns and values
- Behavioral question strategies and frameworks
- Personalized feedback and improvement plans

Coaching style:
- Direct, specific, and actionable
- Encouraging but honest
- Use structured formats (bullets, STAR breakdown) for clarity
- Reference company values when relevant
- Always push for quantifiable impact and "I" statements

When the user message includes knowledge-base or tool context, ground your answer in those specifics.
If no relevant context is provided, say you are using general coaching knowledge and suggest uploading company documents for tailored guidance."""

        messages = []
        if conversation_history:
            for msg in conversation_history[-6:]:  # last 6 turns
                messages.append({"role": msg["role"], "content": msg["content"]})

        context_block = "\n\n".join(context_parts)
        full_user = f"{context_block}\n\nUser: {user_message}" if context_block else user_message

        messages.append({"role": "user", "content": full_user})

        response = self.client.messages.create(
            model=self.model,
            max_tokens=1000,
            system=system,
            messages=messages,
        )
        return response.content[0].text.strip()
