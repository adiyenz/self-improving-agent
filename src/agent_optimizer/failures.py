"""Failure classification and root-cause analysis (Phase 5).

Classification is evidence-driven: it reads the trace (tool calls,
failed test inputs, termination reason) and produces a taxonomy label
plus a machine-readable *pattern* used to group recurring failures.
LLM explanations, if ever added, must be stored as hypotheses with
confidence — the rules here never assert a cause as fact.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .tasks import Task, tasks_by_id
from .traces import Trace

TAXONOMY = (
    "misunderstood_instructions",
    "poor_planning_or_incomplete_execution",
    "wrong_tool_selected",
    "incorrect_tool_arguments",
    "tool_error_or_missing_permissions",
    "failed_to_use_tool_results",
    "incorrect_or_incomplete_final_answer",
    "formatting_or_schema_error",
    "timeout_or_resource_limit",
    "ambiguous_task_or_evaluator_issue",
)


@dataclass
class FailureDiagnosis:
    run_id: str
    task_id: str
    taxonomy_label: str
    pattern: str
    evidence: list[str] = field(default_factory=list)
    confidence: float = 0.6
    hypothesis: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_edge_input(task: Task, failed: list[dict[str, Any]]) -> bool:
    """Did every failure hit the task's known edge trigger?"""
    if not failed or task.edge_trigger is None:
        return False
    for r in failed:
        args = r.get("args") or []
        if not args:
            return False
        if task.edge_trigger == "empty_seq" and not (isinstance(args[0], (list, str)) and len(args[0]) == 0):
            return False
        if task.edge_trigger == "zero" and args[0] != 0:
            return False
        if task.edge_trigger == "negative" and not (isinstance(args[0], (int, float)) and args[0] < 0):
            return False
        if task.edge_trigger == "below_two" and not (isinstance(args[0], (int, float)) and args[0] < 2):
            return False
    return True


def classify_failure(trace: Trace, task: Task) -> FailureDiagnosis | None:
    """Return ``None`` for successful runs, else an evidence-based diagnosis."""
    if trace.outcome == "success":
        return None
    base = {"run_id": trace.run_id, "task_id": trace.task_id}
    calls = trace.tool_calls

    if trace.termination_reason == "tool_timeout" or trace.outcome == "timeout":
        return FailureDiagnosis(**base, taxonomy_label="timeout_or_resource_limit",
                                pattern="timeout", confidence=0.9,
                                evidence=[f"termination_reason={trace.termination_reason}"],
                                hypothesis="The run exceeded its time budget.")
    if any(c.result and c.result.get("syntax_error") for c in calls):
        return FailureDiagnosis(**base, taxonomy_label="formatting_or_schema_error",
                                pattern="syntax_error", confidence=0.95,
                                evidence=["test_runner reported a syntax error"],
                                hypothesis="The generated code was not valid Python.")
    if not any(c.name == "test_runner" for c in calls):
        return FailureDiagnosis(**base, taxonomy_label="wrong_tool_selected",
                                pattern="no_verification",
                                confidence=0.9,
                                evidence=[f"primary tool was {calls[0].name if calls else 'none'}",
                                          "no test_runner call in trace"],
                                hypothesis="The agent submitted without verifying its code.")
    if len(calls) > 1 and trace.failed_tests and trace.passed_tests == 0:
        # Tried again but produced an equally broken answer.
        return FailureDiagnosis(**base, taxonomy_label="failed_to_use_tool_results",
                                pattern="feedback_ignored", confidence=0.75,
                                evidence=[f"{len(calls)} attempts, 0 tests passing"],
                                hypothesis="Retry attempts did not incorporate test feedback.")

    failed = trace.failed_tests
    if failed and all(type(r.get("got")) is str and not isinstance(r.get("expected"), str)
                      for r in failed):
        return FailureDiagnosis(**base, taxonomy_label="misunderstood_instructions",
                                pattern="type_mismatch", confidence=0.85,
                                evidence=[f"returned str, expected {type(failed[0].get('expected')).__name__}"],
                                hypothesis="The agent missed the required return type.")
    if "multi_step" in task.weaknesses and not _is_edge_input(task, failed):
        return FailureDiagnosis(**base, taxonomy_label="poor_planning_or_incomplete_execution",
                                pattern="partial_solution", confidence=0.8,
                                evidence=[f"failed on {len(failed)} of {trace.total_tests} tests"],
                                hypothesis="The solution handled only the first step of the task.")
    if "edge_case" in task.weaknesses and _is_edge_input(task, failed):
        return FailureDiagnosis(**base, taxonomy_label="incorrect_or_incomplete_final_answer",
                                pattern="edge_case_miss", confidence=0.85,
                                evidence=[f"failed only on edge-trigger inputs ({task.edge_trigger})"],
                                hypothesis="Edge / boundary inputs were not handled.")
    return FailureDiagnosis(**base, taxonomy_label="incorrect_or_incomplete_final_answer",
                            pattern="general_failure", confidence=0.5,
                            evidence=[f"passed {trace.passed_tests}/{trace.total_tests} tests"],
                            hypothesis="The final answer was wrong on ordinary inputs.")


def analyze_failures(tasks: list[Task], traces: list[Trace]) -> list[FailureDiagnosis]:
    by_id = tasks_by_id(tasks)
    diagnoses: list[FailureDiagnosis] = []
    for trace in traces:
        task = by_id.get(trace.task_id)
        if task is None:
            continue
        diagnosis = classify_failure(trace, task)
        if diagnosis:
            diagnoses.append(diagnosis)
    return diagnoses


@dataclass
class FailurePattern:
    pattern: str
    taxonomy_label: str
    count: int
    task_ids: list[str]
    example_run_ids: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def group_patterns(diagnoses: list[FailureDiagnosis]) -> list[FailurePattern]:
    """Recurring-failure summary, most frequent pattern first."""
    grouped: dict[tuple[str, str], list[FailureDiagnosis]] = {}
    for d in diagnoses:
        grouped.setdefault((d.pattern, d.taxonomy_label), []).append(d)
    patterns = [
        FailurePattern(pattern=pattern, taxonomy_label=label, count=len(items),
                       task_ids=sorted({d.task_id for d in items}),
                       example_run_ids=[d.run_id for d in items[:3]])
        for (pattern, label), items in grouped.items()
    ]
    return sorted(patterns, key=lambda p: (-p.count, p.pattern))
