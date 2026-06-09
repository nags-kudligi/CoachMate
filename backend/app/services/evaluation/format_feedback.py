"""Format structured evaluation JSON into clean markdown for the UI."""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def _bullet_list(items: List[str]) -> str:
    lines = [f"- {s.strip()}" for s in items if s and str(s).strip()]
    return "\n".join(lines) if lines else "- _None noted._"


def _star_table(star_scores: Optional[Dict[str, Any]]) -> str:
    if not star_scores or not isinstance(star_scores, dict):
        return ""
    rows: List[str] = [
        "| STAR | Score | Coach note |",
        "| --- | ---: | --- |",
    ]
    for component in ("Situation", "Task", "Action", "Result"):
        entry = star_scores.get(component)
        if not isinstance(entry, dict):
            continue
        score = entry.get("score", "—")
        note = str(entry.get("feedback", "")).strip().replace("\n", " ")
        if len(note) > 120:
            note = note[:117] + "…"
        rows.append(f"| **{component}** | {score}/10 | {note or '—'} |")
    return "\n".join(rows) if len(rows) > 2 else ""


def format_evaluation_markdown(
    evaluation: Dict[str, Any],
    *,
    company: str = "",
    question_number: Optional[int] = None,
) -> str:
    """Turn provider evaluation dict into readable markdown (Copilot-style sections)."""
    overall = evaluation.get("overall_score", 0)
    try:
        overall_f = float(overall)
        overall_label = f"{overall_f:.1f}"
    except (TypeError, ValueError):
        overall_label = str(overall)

    company_fit = evaluation.get("company_fit_score")
    fit_line = ""
    if company_fit is not None:
        try:
            fit_line = f"\n\n**{company} fit:** {float(company_fit):.1f}/10"
        except (TypeError, ValueError):
            fit_line = f"\n\n**{company} fit:** {company_fit}/10"

    q_hdr = ""
    if question_number is not None:
        q_hdr = f" · Question {question_number}"

    summary = str(evaluation.get("feedback", "")).strip()
    strengths = [str(s).strip() for s in (evaluation.get("strengths") or []) if str(s).strip()]
    improvements = [
        str(s).strip() for s in (evaluation.get("improvement_areas") or evaluation.get("improvement_suggestions") or [])
        if str(s).strip()
    ]

    parts: List[str] = [
        f"## {overall_label} / 10{q_hdr}",
        "",
        summary or "_No summary provided._",
        fit_line.strip(),
        "",
    ]

    star_block = _star_table(evaluation.get("star_scores"))
    if star_block:
        parts.extend(["### STAR breakdown", "", star_block, ""])

    parts.extend(["### What went well", "", _bullet_list(strengths), "", "### Focus next time", "", _bullet_list(improvements)])

    if company:
        try:
            score_for_tip = float(overall)
        except (TypeError, ValueError):
            score_for_tip = 5.0
        tip = _coaching_tip(score_for_tip, company, improvements)
        if tip:
            parts.extend(["", f"### Tip for **{company}**", "", tip])

    return "\n".join(parts).strip()


def _coaching_tip(overall_score: Any, company: str, improvements: List[str]) -> str:
    try:
        score = float(overall_score)
    except (TypeError, ValueError):
        score = 5.0
    if improvements:
        focus = improvements[0].rstrip(".")
        return f"On your next answer, lead with a measurable **Result**, then tie your actions to **{company}** values—especially around _{focus}_."
    if score >= 8:
        return f"Strong answer. At **{company}**, add one more metric or business impact line to make this interview-ready."
    if score >= 6:
        return f"Good foundation. Sharpen **Action** (what *you* did) and **Result** (numbers/outcomes) for **{company}** bar raisers."
    return f"Rebuild this story with one clear situation, your specific task, 2–3 actions you owned, and a quantified result aligned to **{company}** leadership principles."
