"""Tests for the STAR evaluation harness (ground_truth.json)."""

import json
from pathlib import Path

from evaluation.run_evaluation import _check_case, run_harness
from app.services.interview.answer_evaluator import AnswerEvaluator


GROUND_TRUTH = Path(__file__).resolve().parents[1] / "evaluation" / "ground_truth.json"


def test_ground_truth_file_loads():
    cases = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))
    assert len(cases) >= 6
    assert all("id" in c and "answer" in c for c in cases)


def test_strong_star_case_passes():
    cases = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))
    case = next(c for c in cases if c["id"] == "strong_star_leadership")
    result = _check_case(case, AnswerEvaluator())
    assert result.passed, result.failures


def test_weak_answer_case_passes():
    cases = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))
    case = next(c for c in cases if c["id"] == "weak_one_liner")
    result = _check_case(case, AnswerEvaluator())
    assert result.passed, result.failures


def test_harness_pass_rate():
    report = run_harness(verbose=False)
    assert report["total"] >= 6
    assert report["pass_rate"] == 100.0
    assert report["ordering_check"] is True
