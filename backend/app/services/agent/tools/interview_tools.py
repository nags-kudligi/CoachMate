"""Interview tools for the InterviewCoachAgent."""

import random
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.services.agent.tools.base_tool import BaseTool, ToolInput, ToolOutput
from app.services.interview.answer_evaluator import AnswerEvaluator


# ─────────────────────────────────────────────────────────────────────────────
# Shared fallback question bank (used only when RAG returns nothing)
# ─────────────────────────────────────────────────────────────────────────────
_FALLBACK_QUESTIONS: Dict[str, List[str]] = {
    "leadership": [
        "Tell me about a time you took initiative on a project that was outside your formal responsibilities.",
        "Describe a situation where you had to motivate a team through a period of uncertainty or change.",
        "Tell me about a time you had to make a difficult decision quickly with incomplete information.",
        "Describe a situation where you had to influence colleagues without any direct authority.",
        "Share an example of when you identified a strategic opportunity and drove it to completion.",
    ],
    "teamwork": [
        "Tell me about a time you worked with a difficult team member to deliver a shared goal.",
        "Describe a situation where you had to collaborate across departments or functions.",
        "Share an example of when you had to build consensus among people with conflicting priorities.",
        "Tell me about a time you had to adapt quickly to a new team's working style.",
        "Describe a conflict with a coworker and how you resolved it constructively.",
    ],
    "problem-solving": [
        "Describe a complex problem you had to break down and solve systematically.",
        "Tell me about a time you improved a broken or inefficient process.",
        "Share an example of when you had to find a creative solution under tight constraints.",
        "Describe a situation where you had to solve a problem with very limited resources.",
        "Tell me about a time you identified the root cause of an issue that others had missed.",
    ],
    "failure": [
        "Tell me about your most significant professional failure and what you learned from it.",
        "Describe a time when you received critical feedback that was hard to hear. How did you respond?",
        "Share an example of when you made a mistake that affected others and how you recovered.",
        "Tell me about a project or goal that did not go as planned. What would you do differently?",
        "Describe a situation where you had to admit you were wrong and change course.",
    ],
    "results": [
        "Describe your most impactful professional accomplishment and the metrics behind it.",
        "Tell me about a time you consistently exceeded the expectations of the role.",
        "Share an example of when you delivered a high-quality result under a very tight deadline.",
        "Describe a situation where you had to balance multiple competing priorities to hit a goal.",
        "Tell me about a time you delivered measurable value to customers or the business.",
    ],
    "customer-focus": [
        "Tell me about a time you went above and beyond for a customer or user.",
        "Describe a situation where you had to say no to a customer request and how you handled it.",
        "Share an example of when you turned around a dissatisfied customer relationship.",
        "Tell me about a time you uncovered an unmet customer need and acted on it.",
        "Describe a situation where customer or user feedback changed your approach.",
    ],
}

_TIPS_BY_CATEGORY: Dict[str, List[str]] = {
    "leadership": [
        "Use 'I' statements to show direct ownership of decisions",
        "Quantify the impact on the team or business when possible",
        "Highlight how you brought others along, not just your solo actions",
        "Demonstrate strategic thinking beyond the immediate task",
    ],
    "teamwork": [
        "Show collaboration and communication skills explicitly",
        "Focus on how conflict was resolved, not just that it was",
        "Emphasise team success while still showing your individual contribution",
        "Demonstrate emotional intelligence and perspective-taking",
    ],
    "problem-solving": [
        "Walk through your analytical process step by step",
        "Mention alternatives you considered before choosing your approach",
        "Highlight any creative or non-obvious insight",
        "Show how you validated that your solution worked",
    ],
    "failure": [
        "Take clear personal responsibility — avoid blaming circumstances",
        "Focus on specific lessons learned and how you applied them",
        "Show resilience: what changed in your behaviour or approach afterwards",
        "Keep the failure proportionate; don't trivialise or catastrophise",
    ],
    "results": [
        "Lead with specific metrics: percentages, dollar values, time saved",
        "Connect your actions directly to the business outcome",
        "Include timeline context to demonstrate efficiency",
        "Distinguish your contribution from the team's overall effort",
    ],
    "customer-focus": [
        "Show empathy and genuine curiosity about the customer's situation",
        "Describe how you balanced customer needs with business constraints",
        "Include any customer satisfaction metrics or follow-up signals",
        "Demonstrate professionalism even under pressure",
    ],
}


# ─────────────────────────────────────────────────────────────────────────────
# I/O schemas
# ─────────────────────────────────────────────────────────────────────────────
class GenerateQuestionInput(ToolInput):
    category: str = Field(..., description=(
        "Category: 'leadership', 'teamwork', 'problem-solving', 'failure', 'results', 'customer-focus'"
    ))
    difficulty: str = Field(default="medium", description="'easy', 'medium', or 'hard'")
    company_type: str = Field(default="tech", description="'tech', 'finance', 'healthcare', 'retail', 'general'")
    company: str = Field(default="", description="Specific company name for RAG-grounded context")


class GenerateQuestionOutput(ToolOutput):
    question: str = Field(default="")
    category: str = Field(default="")
    tips: List[str] = Field(default=[])
    rag_grounded: bool = Field(default=False, description="True when the question was grounded in RAG results")


class EvaluateAnswerInput(ToolInput):
    answer: str = Field(..., description="The behavioral interview answer to evaluate")
    question: str = Field(default="", description="The original question (optional context)")
    question_type: str = Field(default="general", description="Type of question being answered")


class EvaluateAnswerOutput(ToolOutput):
    evaluation: Dict[str, Any] = Field(default={})
    overall_score: float = Field(default=0.0)
    feedback: str = Field(default="")
    missing_components: List[str] = Field(default=[])


class RewriteAnswerInput(ToolInput):
    original_answer: str = Field(..., description="The original behavioral interview answer")
    evaluation: Dict[str, Any] = Field(
        default={},
        description=(
            "Evaluation dict from a prior EvaluateAnswerTool call. "
            "When supplied the tool reuses those scores instead of re-evaluating."
        ),
    )
    focus_areas: List[str] = Field(default=[], description="Specific areas to focus on improving")


class RewriteAnswerOutput(ToolOutput):
    improved_answer: str = Field(default="")
    improvements_made: List[str] = Field(default=[])
    new_score: float = Field(default=0.0)


class RetrieveExamplesInput(ToolInput):
    query: str = Field(..., description="Search query for example answers")
    category: str = Field(default="", description="Specific category to filter examples")
    max_examples: int = Field(default=3, description="Maximum number of examples to retrieve")


class RetrieveExamplesOutput(ToolOutput):
    examples: List[Dict[str, Any]] = Field(default=[])
    total_found: int = Field(default=0)


# ─────────────────────────────────────────────────────────────────────────────
# GenerateQuestionTool — RAG-grounded, falls back to curated bank
# ─────────────────────────────────────────────────────────────────────────────
class GenerateQuestionTool(BaseTool):
    """
    Generate behavioral interview questions.

    Primary path: queries the RAG knowledge base for company/category-specific
    context and derives the question from those results so it is grounded in
    real material rather than a static template.

    Fallback path: when the RAG pipeline is unavailable or returns no hits, a
    curated question is selected from the in-class bank (same UX, flagged by
    rag_grounded=False in the output).
    """

    def __init__(self, rag_pipeline=None):
        super().__init__(
            name="generate_question",
            description="Generate RAG-grounded behavioral interview questions by category",
        )
        self.rag_pipeline = rag_pipeline

    async def execute(self, input_data: Dict[str, Any]) -> GenerateQuestionOutput:
        try:
            validated = self.validate_input(input_data)
            category = validated.category
            difficulty = validated.difficulty
            company = validated.company or ""

            # ── 1. Try RAG-grounded generation ────────────────────────────
            if self.rag_pipeline:
                rag_question = await self._rag_grounded_question(
                    category=category,
                    company=company,
                    difficulty=difficulty,
                )
                if rag_question:
                    tips = _TIPS_BY_CATEGORY.get(category, _TIPS_BY_CATEGORY["leadership"])
                    return GenerateQuestionOutput(
                        success=True,
                        data={"question": rag_question, "category": category, "tips": tips},
                        question=rag_question,
                        category=category,
                        tips=tips,
                        rag_grounded=True,
                    )

            # ── 2. Fallback to curated bank ────────────────────────────────
            question = self._fallback_question(category, difficulty)
            tips = _TIPS_BY_CATEGORY.get(category, _TIPS_BY_CATEGORY["leadership"])
            return GenerateQuestionOutput(
                success=True,
                data={"question": question, "category": category, "tips": tips},
                question=question,
                category=category,
                tips=tips,
                rag_grounded=False,
            )

        except Exception as e:
            return GenerateQuestionOutput(
                success=False,
                error_message=f"Error generating question: {e}",
            )

    async def _rag_grounded_question(
        self, category: str, company: str, difficulty: str
    ) -> Optional[str]:
        """
        Query the RAG pipeline and extract a question stem from the top result.
        Returns None if nothing useful was retrieved.
        """
        try:
            query_parts = [f"{category} behavioral interview question example"]
            if company:
                query_parts.append(f"{company} interview culture values")
            query = " ".join(query_parts)

            result = await self.rag_pipeline.query(query_text=query, max_results=3)
            if not result.get("success"):
                return None

            rows = result.get("results") or []
            if not rows:
                return None

            # Use the highest-scoring chunk as context for a deterministic template
            top_content = rows[0]["content"][:600].strip()
            if len(top_content) < 40:
                return None

            # Build a question that explicitly anchors to retrieved content
            company_ctx = f" (for a {company} interview)" if company else ""
            difficulty_prefix = {
                "hard": "Walk me in detail through a particularly challenging situation where ",
                "easy": "Tell me about a time when ",
            }.get(difficulty, "Describe a specific situation where ")

            snippet = top_content[:200].rstrip(".,;:")
            question = (
                f"{difficulty_prefix}you demonstrated {category.replace('-', ' ')} skills. "
                f"Draw on a real example relevant to: \"{snippet}\"{company_ctx}."
            )
            return question

        except Exception:
            return None

    def _fallback_question(self, category: str, difficulty: str) -> str:
        bank = _FALLBACK_QUESTIONS.get(category, _FALLBACK_QUESTIONS["leadership"])
        question = random.choice(bank)
        if difficulty == "hard":
            question = "In a particularly high-stakes situation: " + question
        elif difficulty == "easy":
            question = "In a straightforward setting: " + question
        return question

    def get_input_schema(self) -> type:
        return GenerateQuestionInput


# ─────────────────────────────────────────────────────────────────────────────
# EvaluateAnswerTool
# ─────────────────────────────────────────────────────────────────────────────
class EvaluateAnswerTool(BaseTool):
    """Evaluate behavioral interview answers using the STAR framework."""

    def __init__(self):
        super().__init__(
            name="evaluate_answer",
            description="Evaluate behavioral interview answers using STAR framework and provide detailed feedback",
        )
        self.evaluator = AnswerEvaluator()

    async def execute(self, input_data: Dict[str, Any]) -> EvaluateAnswerOutput:
        try:
            validated = self.validate_input(input_data)
            evaluation = self.evaluator.evaluate_answer(validated.answer, validated.question_type)

            eval_dict = {
                "situation": {
                    "score": evaluation.situation.score,
                    "text": evaluation.situation.text,
                    "strengths": evaluation.situation.strengths,
                    "issues": evaluation.situation.issues,
                },
                "task": {
                    "score": evaluation.task.score,
                    "text": evaluation.task.text,
                    "strengths": evaluation.task.strengths,
                    "issues": evaluation.task.issues,
                },
                "action": {
                    "score": evaluation.action.score,
                    "text": evaluation.action.text,
                    "strengths": evaluation.action.strengths,
                    "issues": evaluation.action.issues,
                },
                "result": {
                    "score": evaluation.result.score,
                    "text": evaluation.result.text,
                    "strengths": evaluation.result.strengths,
                    "issues": evaluation.result.issues,
                },
                "missing_components": [c.value for c in evaluation.missing_components],
                "improvement_suggestions": evaluation.improvement_suggestions,
                "overall_score": evaluation.overall_score,
                "overall_feedback": evaluation.overall_feedback,
            }

            return EvaluateAnswerOutput(
                success=True,
                data={"evaluation": eval_dict, "overall_score": evaluation.overall_score,
                      "feedback": evaluation.overall_feedback},
                evaluation=eval_dict,
                overall_score=evaluation.overall_score,
                feedback=evaluation.overall_feedback,
                missing_components=[c.value for c in evaluation.missing_components],
            )

        except Exception as e:
            return EvaluateAnswerOutput(
                success=False,
                error_message=f"Error evaluating answer: {e}",
            )

    def get_input_schema(self) -> type:
        return EvaluateAnswerInput


# ─────────────────────────────────────────────────────────────────────────────
# RewriteAnswerTool — fixed: reuses caller's evaluation dict instead of
# silently re-running evaluate_answer and discarding the passed-in scores.
# ─────────────────────────────────────────────────────────────────────────────
class RewriteAnswerTool(BaseTool):
    """Rewrite and improve behavioral interview answers to strengthen STAR structure."""

    def __init__(self):
        super().__init__(
            name="rewrite_answer",
            description="Rewrite behavioral interview answers to improve STAR structure and impact",
        )
        self.evaluator = AnswerEvaluator()

    async def execute(self, input_data: Dict[str, Any]) -> RewriteAnswerOutput:
        try:
            validated = self.validate_input(input_data)
            original_answer = validated.original_answer
            passed_evaluation = validated.evaluation  # may be empty dict

            # ── Use the caller's evaluation when available; only re-evaluate when absent ──
            if passed_evaluation and all(
                k in passed_evaluation for k in ("situation", "task", "action", "result")
            ):
                # Reconstruct a lightweight object the rewrite helper can use
                evaluation = self.evaluator.evaluate_answer(original_answer, "general")
                # Override scores with the caller's values so feedback stays consistent
                try:
                    evaluation.situation.score = float(
                        passed_evaluation["situation"].get("score", evaluation.situation.score)
                    )
                    evaluation.task.score = float(
                        passed_evaluation["task"].get("score", evaluation.task.score)
                    )
                    evaluation.action.score = float(
                        passed_evaluation["action"].get("score", evaluation.action.score)
                    )
                    evaluation.result.score = float(
                        passed_evaluation["result"].get("score", evaluation.result.score)
                    )
                    evaluation.overall_score = (
                        evaluation.situation.score
                        + evaluation.task.score
                        + evaluation.action.score
                        + evaluation.result.score
                    ) / 4.0
                except (KeyError, TypeError, ValueError):
                    pass  # scores stay as freshly calculated above
            else:
                # No evaluation provided — run a fresh one
                evaluation = self.evaluator.evaluate_answer(original_answer, "general")

            improved_answer = self.evaluator.rewrite_answer(original_answer, evaluation)

            improvements: List[str] = []
            if evaluation.situation.score < 4:
                improvements.append("Expanded the situation with richer context and stakes")
            if evaluation.task.score < 4:
                improvements.append("Clarified the task: what you were responsible for and why")
            if evaluation.action.score < 4:
                improvements.append("Strengthened actions with specific first-person steps")
            if evaluation.result.score < 4:
                improvements.append("Added measurable results and business impact")

            if validated.focus_areas:
                improvements.extend(
                    [f"Addressed focus area: {area}" for area in validated.focus_areas]
                )

            new_score = min(5.0, evaluation.overall_score + 1.5)

            return RewriteAnswerOutput(
                success=True,
                data={"improved_answer": improved_answer, "improvements_made": improvements,
                      "new_score": new_score},
                improved_answer=improved_answer,
                improvements_made=improvements,
                new_score=new_score,
            )

        except Exception as e:
            return RewriteAnswerOutput(
                success=False,
                error_message=f"Error rewriting answer: {e}",
            )

    def get_input_schema(self) -> type:
        return RewriteAnswerInput


# ─────────────────────────────────────────────────────────────────────────────
# RetrieveExamplesTool
# ─────────────────────────────────────────────────────────────────────────────
class RetrieveExamplesTool(BaseTool):
    """Retrieve example behavioral interview answers from the RAG knowledge base."""

    def __init__(self, rag_pipeline):
        super().__init__(
            name="retrieve_examples",
            description="Retrieve example behavioral interview answers from knowledge base",
        )
        self.rag_pipeline = rag_pipeline

    async def execute(self, input_data: Dict[str, Any]) -> RetrieveExamplesOutput:
        try:
            validated = self.validate_input(input_data)
            search_query = validated.query
            if validated.category:
                search_query += f" {validated.category} examples"

            response = await self.rag_pipeline.query(
                query_text=search_query,
                max_results=validated.max_examples,
            )

            if response["success"]:
                examples = [
                    {
                        "content": r["content"],
                        "source": r["filename"],
                        "similarity_score": r["similarity_score"],
                        "category": validated.category or "general",
                    }
                    for r in response["results"]
                ]
                return RetrieveExamplesOutput(
                    success=True,
                    data={"examples": examples, "total_found": response["total_found"]},
                    examples=examples,
                    total_found=response["total_found"],
                )
            else:
                return RetrieveExamplesOutput(
                    success=False,
                    error_message=response.get("error", "Failed to retrieve examples"),
                )

        except Exception as e:
            return RetrieveExamplesOutput(
                success=False,
                error_message=f"Error retrieving examples: {e}",
            )

    def get_input_schema(self) -> type:
        return RetrieveExamplesInput
