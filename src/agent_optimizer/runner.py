"""Agent runner (Phase 3).

Runs one task against one config through the allowlisted tools, in a
time/token-bounded loop, and records a full :class:`Trace`. The runner
knows nothing about scoring policy beyond executing tests for feedback;
the evaluator re-scores final code deterministically.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

from .backends import Backend
from .config import AgentConfig
from .evaluator import execute_code
from .tasks import Task
from .traces import ToolCall, Trace, TraceStore


@dataclass
class RunResult:
    trace: Trace
    success: bool


def render_prompt(config: AgentConfig, task: Task) -> str:
    """The system prompt plus task instruction shown to the agent."""
    tools = "\n".join(f"- {name}: {desc}" for name, desc in config.tools.descriptions.items())
    return f"{config.prompt_template}\n\nAvailable tools:\n{tools}"


def run_task(task: Task, config: AgentConfig, backend: Backend,
             store: TraceStore | None = None, version_id: str | None = None,
             run_id: str | None = None) -> RunResult:
    """Execute one task, honouring retries / max_steps / limits."""
    config.validate()
    start = time.perf_counter()
    run_id = run_id or f"run-{uuid.uuid4().hex[:12]}"
    primary_tool = config.tools.priority[0] if config.tools.priority else "guess_submit"
    max_attempts = min(config.workflow.max_steps, 1 + config.workflow.retries)
    max_attempts = min(max_attempts, config.limits["max_steps_per_run"])

    trace = Trace(
        run_id=run_id, task_id=task.id, split=task.split,
        config_hash=config.config_hash, version_id=version_id, model=config.model,
        prompt_template=render_prompt(config, task),
        tool_config=config.tools.to_dict(), workflow=config.workflow.to_dict(),
        messages=[
            {"role": "system", "content": config.prompt_template},
            {"role": "user", "content": task.instruction},
        ],
        total_tests=len(task.tests),
    )

    feedback: str | None = None
    for attempt in range(max_attempts):
        generation = backend.generate(task, config, attempt, feedback)
        trace.prompt_tokens += generation.prompt_tokens
        trace.completion_tokens += generation.completion_tokens
        trace.cost_usd += (generation.prompt_tokens + generation.completion_tokens) / 1000 \
            * config.price_per_1k_tokens_usd
        trace.final_code = generation.code

        if primary_tool == "test_runner":
            outcome = execute_code(generation.code, task,
                                   timeout=config.limits["timeout_seconds"])
            trace.tool_calls.append(ToolCall(
                name="test_runner", attempt=attempt,
                arguments={"function": task.function_name, "code_chars": len(generation.code)},
                result={"passed": outcome.passed, "total": len(outcome.results),
                        "timed_out": outcome.timed_out,
                        "syntax_error": bool(outcome.syntax_error)}))
            if outcome.timed_out:
                trace.outcome, trace.termination_reason = "timeout", "tool_timeout"
                break
            if outcome.all_passed:
                trace.outcome, trace.termination_reason = "success", "all_tests_passed"
                trace.passed_tests, trace.failed_tests = outcome.passed, []
                break
            trace.passed_tests, trace.failed_tests = outcome.passed, outcome.failed
            feedback = "\n".join(
                f"args={r['args']} expected={r['expected']!r} got={r['got']!r}"
                for r in outcome.failed)
            if attempt + 1 >= max_attempts:
                trace.outcome, trace.termination_reason = "tests_failed", "max_attempts_reached"
        else:
            # Agent submitted without testing (wrong-tool-selection failure).
            trace.tool_calls.append(ToolCall(
                name=primary_tool, attempt=attempt,
                arguments={"function": task.function_name},
                result={"submitted_without_testing": True}))
            outcome = execute_code(generation.code, task,
                                   timeout=config.limits["timeout_seconds"])
            trace.passed_tests, trace.failed_tests = outcome.passed, outcome.failed
            if outcome.all_passed:
                trace.outcome, trace.termination_reason = "success", "submitted_and_passed"
            else:
                trace.outcome, trace.termination_reason = "tests_failed", "no_verification_tool"
            break

    if trace.outcome == "unknown":  # pragma: no cover - defensive
        trace.outcome, trace.termination_reason = "tests_failed", "loop_exhausted"
    if trace.cost_usd > config.limits["max_cost_per_task_usd"]:
        trace.termination_reason += " (cost limit exceeded)"

    trace.latency_seconds = round(time.perf_counter() - start, 4)
    if store is not None:
        store.append(trace)
    return RunResult(trace=trace, success=trace.outcome == "success")


def run_suite(tasks: list[Task], config: AgentConfig, backend: Backend,
              store: TraceStore | None = None, version_id: str | None = None) -> list[Trace]:
    """Run a whole benchmark split, returning traces in task order."""
    return [run_task(t, config, backend, store=store, version_id=version_id).trace
            for t in tasks]
