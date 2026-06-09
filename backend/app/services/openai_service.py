"""
OpenAI service — fallback LLM for when Anthropic fails.
"""

import openai
import json
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
from app.core.config import settings

logger = logging.getLogger(__name__)


class OpenAIService:
    """Service for interacting with OpenAI API as fallback."""

    def __init__(self):
        self.client = openai.OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_model

    async def evaluate_answer(
        self,
        question: str,
        answer: str,
        company: str,
        company_values_context: str,
        question_number: int = 1,
        total_questions: int = 5,
    ) -> Dict[str, Any]:
        """Evaluate a STAR answer using OpenAI."""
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
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                max_tokens=1500,
                temperature=0.3
            )
            
            raw = response.choices[0].message.content.strip()
            raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            evaluation = json.loads(raw)
            evaluation["question_number"] = question_number
            evaluation["company"] = company
            evaluation["evaluated_at"] = datetime.utcnow().isoformat()
            return evaluation
        except Exception as e:
            logger.error(f"OpenAI evaluate_answer failed: {e}")
            raise

    async def generate_single_question(
        self,
        company: str,
        rag_context: Optional[str] = None,
        session_context: Optional[str] = None,
        general_behavioral_only: bool = False,
    ) -> str:
        """Return one behavioral interview question as plain text."""
        if general_behavioral_only:
            rag_context = None
        ctx = f"\n\nCompany / role context from knowledge base:\n{rag_context}\n" if rag_context else ""
        sess = f"\n\n{session_context}\n" if session_context else ""
        general_note = ""
        if general_behavioral_only:
            general_note = (
                " This is a general behavioral slot: do NOT reference or assume any resume, employer, "
                "degree, project, or named credential. The question must apply to any candidate. Treat "
                f"{company} as the interview target only, not as the candidate's past employer."
            )
        system = (
            f"You write one sharp behavioral interview question for candidates preparing for a {company} interview. "
            "Use STAR-style framing. Output only the question text — no title, no quotes, no JSON. "
            "Each call must produce a clearly different scenario from prior questions in the session. "
            f"Do not imply the candidate previously worked at {company} unless the provided context explicitly says so."
            + general_note
        )
        user = f"Generate exactly one question for {company}.{ctx}{sess}"
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                max_tokens=400,
                temperature=0.9,
            )
            text = (response.choices[0].message.content or "").strip()
            return text.lstrip("“\"'").rstrip("”\"'").strip()
        except Exception as e:
            logger.error(f"OpenAI generate_single_question failed: {e}")
            raise
