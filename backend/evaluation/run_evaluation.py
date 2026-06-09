#!/usr/bin/env python3
"""
STAR evaluation harness — compares AnswerEvaluator output to ground_truth.json.

Usage:
    cd backend && python -m evaluation.run_evaluation
    cd backend && python -m evaluation.run_evaluation --verbose
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from app.services.interview.answer_evaluator import AnswerEvaluator

GROUND_TRUTH_PATH = Path(__file__).parent / "ground_truth.json"


@dataclass
class CaseResult:
    case_id: str
    passed: bool
    overall_score: float
    components_found: int
    missing_count: int
    failures: List[str] = field(default_factory=list)


def _count_components(evaluator: AnswerEvaluator, answer: str, question_type: str) -> tuple[float, int, int]:
    ev = evaluator.evaluate_answer(answer, question_type)
    components = sum(
        1 for comp in (ev.situation, ev.task, ev.action, ev.result)
        if comp.score > 2 and comp.text and len(comp.text.strip()) >= 10
    )
    missing = len(ev.missing_components)
    return ev.overall_score, components, missing


def _check_case(case: Dict[str, Any], evaluator: AnswerEvaluator) -> CaseResult:
    case_id = case["id"]
    answer = case["answer"]
    qtype = case.get("question_type", "general")

    overall, components, missing = _count_components(evaluator, answer, qtype)
    failures: List[str] = []

    if "expected_overall_min" in case and overall < case["expected_overall_min"]:
        failures.append(
            f"overall {overall:.2f} < min {case['expected_overall_min']}"
        )
    if "expected_overall_max" in case and overall > case["expected_overall_max"]:
        failures.append(
            f"overall {overall:.2f} > max {case['expected_overall_max']}"
        )
    if "expected_components_min" in case and components < case["expected_components_min"]:
        failures.append(
            f"components {components} < min {case['expected_components_min']}"
        )
    if "expected_missing_max" in case and missing > case["expected_missing_max"]:
        failures.append(
            f"missing {missing} > max {case['expected_missing_max']}"
        )
    if "expected_missing_min" in case and missing < case["expected_missing_min"]:
        failures.append(
            f"missing {missing} < min {case['expected_missing_min']}"
        )

    return CaseResult(
        case_id=case_id,
        passed=len(failures) == 0,
        overall_score=overall,
        components_found=components,
        missing_count=missing,
        failures=failures,
    )


def _check_relative_ordering(cases: List[Dict[str, Any]], results: List[CaseResult]) -> List[str]:
    """Ensure detailed answers score higher than one-liner weak answers."""
    by_id = {r.case_id: r for r in results}
    failures: List[str] = []
    weak = by_id.get("weak_one_liner")
    detailed = by_id.get("failure_story")
    if weak and detailed and detailed.overall_score <= weak.overall_score:
        failures.append(
            f"ordering: failure_story ({detailed.overall_score}) should exceed "
            f"weak_one_liner ({weak.overall_score})"
        )
    return failures


def run_harness(*, verbose: bool = False) -> Dict[str, Any]:
    cases = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    evaluator = AnswerEvaluator()
    results = [_check_case(case, evaluator) for case in cases]
    ordering_failures = _check_relative_ordering(cases, results)

    passed = sum(1 for r in results if r.passed)
    total = len(results)
    ordering_ok = len(ordering_failures) == 0
    report = {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "ordering_check": ordering_ok,
        "ordering_failures": ordering_failures,
        "pass_rate": round(passed / total * 100, 1) if total else 0.0,
        "cases": [
            {
                "id": r.case_id,
                "passed": r.passed,
                "overall_score": round(r.overall_score, 2),
                "components_found": r.components_found,
                "missing_count": r.missing_count,
                "failures": r.failures,
            }
            for r in results
        ],
    }

    if verbose:
        for r in results:
            status = "PASS" if r.passed else "FAIL"
            print(f"[{status}] {r.case_id} — score={r.overall_score:.2f} components={r.components_found} missing={r.missing_count}")
            for f in r.failures:
                print(f"         {f}")

    print(f"\nEvaluation harness: {passed}/{total} passed ({report['pass_rate']}%)")
    if ordering_ok:
        print("Relative ordering check: PASS (detailed answers score above weak one-liners)")
    else:
        for msg in ordering_failures:
            print(f"Relative ordering check: FAIL — {msg}")
    return report


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run STAR evaluation harness")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)

    report = run_harness(verbose=args.verbose)
    ok = report["failed"] == 0 and report.get("ordering_check", True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
