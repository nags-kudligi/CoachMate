"""
Gemini service — primary LLM for question generation, evaluation, and final assessment.
Uses Google's Gemini API with free tier models.
"""

import google.generativeai as genai
import json
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
from app.core.config import settings

logger = logging.getLogger(__name__)


class GeminiService:
    """Service for interacting with Gemini API."""

    def __init__(self):
        genai.configure(api_key=settings.gemini_api_key)
        # Use free tier model - gemini-1.5-flash is free and fast
        self.model = genai.GenerativeModel(settings.gemini_model)

    async def generate_interview_questions(
        self,
        company: str,
        num_questions: int = 5,
        rag_context: Optional[str] = None,
        session_context: Optional[str] = None,
        general_behavioral_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """Generate company-specific behavioral questions using Gemini + optional RAG context."""
        if general_behavioral_only:
            rag_context = None
        context_section = f"\n\nCompany Knowledge Base Context:\n{rag_context}\n" if rag_context else ""
        session_section = f"\n\nSESSION / VARIETY (follow strictly):\n{session_context}\n" if session_context else ""
        general_only_section = ""
        if general_behavioral_only:
            general_only_section = """
CRITICAL — general behavioral slot (no resume):
- Ask a standard behavioral question any candidate could answer; do NOT reference or assume a specific resume, employer, degree, project, or skill from any candidate profile.
- Do NOT personalize to an individual; keep the scenario universal while still reflecting broad expectations for """ + company + """ interviews.
- Frame """ + company + """ as the interview target only. Do NOT imply the candidate previously worked at """ + company + """ unless the resume/context explicitly says so.
"""

        prompt = f"""Generate exactly {num_questions} behavioral interview questions for {company}.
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
            response = self.model.generate_content(prompt)
            raw = response.text.strip()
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

    async def evaluate_answer(
        self,
        question: str,
        answer: str,
        company: str,
        company_values_context: str,
        question_number: int = 1,
        total_questions: int = 5,
    ) -> Dict[str, Any]:
        """Evaluate a STAR answer using Gemini. Returns structured evaluation dict."""
        if not company_values_context or not company_values_context.strip():
            raise ValueError("company_values_context is required for evaluation")
        prompt = f"""Evaluate this answer for Question {question_number}/{total_questions}:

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
  "feedback": "2-3 clear sentences summarizing the answer; reference {company} values where relevant"
}}

Scoring: each STAR component 1-10, overall = average, company_fit 1-10."""

        try:
            response = self.model.generate_content(prompt)
            raw = response.text.strip()
            raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            evaluation = json.loads(raw)
            evaluation["question_number"] = question_number
            evaluation["company"] = company
            evaluation["evaluated_at"] = datetime.utcnow().isoformat()
            return evaluation
        except Exception as e:
            logger.error(f"evaluate_answer failed: {e}")
            raise

    async def generate_personalized_resume_question(
        self,
        system: str,
        user: str,
        max_output_tokens: int = 384,
        temperature: float = 0.75,
    ) -> str:
        """
        One-shot behavioral question from resume + company context (used by ResumeRAGPipeline).
        Matches other flows: Gemini primary for CoachMate.
        """
        prompt = f"{system}\n\n{user}"
        try:
            gen_cfg = genai.GenerationConfig(
                max_output_tokens=max_output_tokens,
                temperature=temperature,
            )
            response = self.model.generate_content(prompt, generation_config=gen_cfg)
        except (TypeError, AttributeError):
            response = self.model.generate_content(prompt)
        try:
            text = (response.text or "").strip()
        except ValueError:
            # Blocked or empty candidates
            logger.warning("Gemini returned no text for personalized resume question")
            return ""
        return text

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

        prompt = f"""Generate a final assessment for a candidate who completed a {company} behavioral interview.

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
            response = self.model.generate_content(prompt)
            raw = response.text.strip()
            raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            assessment = json.loads(raw)
            assessment["company"] = company
            assessment["total_questions"] = len(all_evaluations)
            assessment["assessed_at"] = datetime.utcnow().isoformat()
            return assessment
        except Exception as e:
            logger.error(f"generate_final_assessment failed: {e}")
            raise

    async def coach_chat(
        self,
        user_message: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        rag_context: Optional[str] = None,
        user_memory: Optional[str] = None,
    ) -> str:
        """General coaching conversation with optional RAG context and memory (Gemini)."""
        context_parts = []
        if rag_context:
            context_parts.append(f"Relevant Knowledge Base:\n{rag_context}")
        if user_memory:
            context_parts.append(f"User History & Preferences:\n{user_memory}")
        context_block = "\n\n".join(context_parts)

        system_prompt = """You are CoachMate — an expert behavioral interview coach helping candidates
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

Reply as the coach only — no role-play preamble.

When "Context for this turn" or knowledge base text is present, base your answer on it:
quote or paraphrase specifics (company practices, doc titles, bullet facts). If that context is empty or irrelevant, say clearly you are drawing on general interview
coaching knowledge and suggest uploading company-specific documents for tailored help."""

        transcript_parts: List[str] = [f"{system_prompt}\n"]
        if conversation_history:
            for msg in conversation_history[-6:]:
                role = msg.get("role", "user")
                label = "User" if role == "user" else "Assistant"
                transcript_parts.append(f"{label}: {msg.get('content', '')}")
        if context_block:
            transcript_parts.append(f"Context for this turn:\n{context_block}")
        transcript_parts.append(f"User: {user_message}")
        transcript_parts.append("Assistant:")
        prompt = "\n\n".join(transcript_parts)

        try:
            response = self.model.generate_content(prompt)
            if not response.text:
                raise ValueError("Empty Gemini response")
            return response.text.strip()
        except Exception as e:
            logger.error(f"coach_chat failed: {e}")
            raise
