"""Deterministic evaluation (Phase 4).

Candidate code is executed in a subprocess (``python -I``, no user site,
stripped environment) against the task's tests. No LLM judge is needed
for this domain: every task has exact expected outputs, so scoring is
repeatable and the optimizer cannot exploit rubric ambiguity.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import AgentConfig
from .tasks import Task

_RUNNER = r"""
import json, sys, traceback
_data = json.loads(sys.argv[1])
code, function_name, tests = _data["code"], _data["function_name"], _data["tests"]
namespace = {}
try:
    exec(code, namespace)
except Exception:
    print(json.dumps({"syntax_error": traceback.format_exc(limit=2)}))
    sys.exit(0)
fn = namespace.get(function_name)
if fn is None:
    print(json.dumps({"error": f"function {function_name!r} not defined"}))
    sys.exit(0)
results = []
for i, case in enumerate(tests):
    try:
        got = fn(*case["args"])
        results.append({"index": i, "args": case["args"], "expected": case["expected"],
                        "got": got, "passed": got == case["expected"]
                        and type(got) is type(case["expected"])})
    except Exception:
        results.append({"index": i, "args": case["args"], "expected": case["expected"],
                        "got": None, "passed": False, "error": traceback.format_exc(limit=2)})
print(json.dumps({"results": results}))
"""


@dataclass
class TestOutcome:
    results: list[dict[str, Any]]  # per-test dicts, see _RUNNER
    syntax_error: str | None = None
    error: str | None = None
    timed_out: bool = False

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.get("passed"))

    @property
    def failed(self) -> list[dict[str, Any]]:
        return [r for r in self.results if not r.get("passed")]

    @property
    def all_passed(self) -> bool:
        return bool(self.results) and not self.failed and not self.syntax_error and not self.error


def execute_code(code: str, task: Task, timeout: float = 5.0) -> TestOutcome:
    """Run ``code`` against ``task``'s tests in an isolated subprocess."""
    payload = json.dumps({
        "code": code, "function_name": task.function_name,
        "tests": [{"args": list(t.args), "expected": t.expected} for t in task.tests],
    })
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _RUNNER, payload],
            capture_output=True, text=True, timeout=timeout, env=env,
        )
    except subprocess.TimeoutExpired:
        return TestOutcome(results=[], timed_out=True)
    if proc.returncode != 0 or not proc.stdout.strip():
        return TestOutcome(results=[], error=(proc.stderr or "runner crashed")[:500])
    try:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return TestOutcome(results=[], error="unparseable evaluator output"[:500])
    return TestOutcome(results=data.get("results", []),
                       syntax_error=data.get("syntax_error"), error=data.get("error"))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

@dataclass
class Metrics:
    split: str
    tasks_evaluated: int
    tasks_passed: int
    success_rate: float
    by_category: dict[str, float]
    total_tokens: int
    total_cost_usd: float
    cost_per_success_usd: float | None
    mean_latency_seconds: float
    recurring_failure_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_metrics(split: str, traces: list[Any]) -> Metrics:
    """Aggregate per-run traces into the Phase-1 metric set."""
    passed = [t for t in traces if t.outcome == "success"]
    by_cat: dict[str, list[bool]] = {}
    for t in traces:
        by_cat.setdefault(t.split and _category_hint(t), []).append(t.outcome == "success")
    # Category is not stored on traces; callers that need it use
    # compute_metrics_for_tasks instead. Kept for API completeness.
    return Metrics(
        split=split, tasks_evaluated=len(traces), tasks_passed=len(passed),
        success_rate=(len(passed) / len(traces)) if traces else 0.0,
        by_category={k: sum(v) / len(v) for k, v in by_cat.items()},
        total_tokens=sum(t.prompt_tokens + t.completion_tokens for t in traces),
        total_cost_usd=round(sum(t.cost_usd for t in traces), 6),
        cost_per_success_usd=(round(sum(t.cost_usd for t in traces) / len(passed), 6)
                              if passed else None),
        mean_latency_seconds=(sum(t.latency_seconds for t in traces) / len(traces))
        if traces else 0.0,
    )


def _category_hint(trace: Any) -> str:
    return getattr(trace, "category", "unknown")


def compute_metrics_for_tasks(split: str, tasks: list[Task], traces: list[Any]) -> Metrics:
    by_id = {t.id: t for t in tasks}
    by_cat: dict[str, list[bool]] = {}
    for trace in traces:
        task = by_id.get(trace.task_id)
        if task is not None:
            by_cat.setdefault(task.category, []).append(trace.outcome == "success")
    base = compute_metrics(split, traces)
    base.by_category = {k: sum(v) / len(v) for k, v in sorted(by_cat.items())}
    return base
