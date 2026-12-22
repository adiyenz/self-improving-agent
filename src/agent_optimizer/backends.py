"""Agent backends (Phase 3).

The runner talks only to the :class:`Backend` protocol, so the simulated
backend used for the MVP can be swapped for a real LLM without touching
the runner, evaluator, or optimizer.

:class:`SimulatedBackend` is deterministic: given a task and a config it
always generates the same code. Its behaviour models the config levers
the optimizer controls:

* prompt instructions mentioning edge cases / exact return types fix
  those failure modes in the *first* attempt;
* ``workflow.planning_steps >= 1`` (or a "decompose" instruction) fixes
  multi-step tasks in the first attempt;
* a retry only repairs a bug if the agent actually used the
  ``test_runner`` (first in ``tools.priority``) *and*
  ``workflow.use_test_feedback`` is on. Retries repair edge-case and
  type bugs; a partial (multi-step) solution needs planning, because
  test feedback alone does not invent the missing decomposition.
"""

from __future__ import annotations

import os
import re
import urllib.request
import json as _json
from dataclasses import dataclass
from typing import Protocol

from .config import AgentConfig
from .solver import correct_code, naive_code
from .tasks import Task


@dataclass
class Generation:
    code: str
    prompt_tokens: int
    completion_tokens: int
    model: str


class Backend(Protocol):
    """Minimal interface every agent backend must satisfy."""

    def generate(self, task: Task, config: AgentConfig, attempt: int,
                 feedback: str | None) -> Generation: ...


# ---------------------------------------------------------------------------
# Simulated backend
# ---------------------------------------------------------------------------

def _prompt_has(prompt: str, *words: str) -> bool:
    lowered = prompt.lower()
    return any(word in lowered for word in words)


def _unmitigated(task: Task, config: AgentConfig) -> list[str]:
    """Weaknesses the *first* attempt will still exhibit."""
    prompt = config.prompt_template
    remaining: list[str] = []
    for weakness in task.weaknesses:
        if weakness == "edge_case" and _prompt_has(prompt, "edge", "empty", "boundary"):
            continue
        if weakness == "type_strict" and _prompt_has(prompt, "return type", "exact type"):
            continue
        if weakness == "multi_step" and (
            config.workflow.planning_steps >= 1 or _prompt_has(prompt, "decompose", "step by step")
        ):
            continue
        remaining.append(weakness)
    return remaining


def _edge_wrapper(task: Task, inner_name: str) -> str:
    """Wrap the correct implementation so it fails on the edge trigger."""
    trigger = task.edge_trigger or "empty_seq"
    if trigger == "empty_seq":
        cond = "isinstance(args[0], (list, str)) and len(args[0]) == 0"
    elif trigger == "zero":
        cond = "args[0] == 0"
    elif trigger == "negative":
        cond = "isinstance(args[0], (int, float)) and args[0] < 0"
    elif trigger == "below_two":
        cond = "isinstance(args[0], (int, float)) and args[0] < 2"
    else:  # pragma: no cover - schema restricts triggers
        raise ValueError(f"unknown edge trigger: {trigger}")
    return (
        f"def {task.function_name}(*args):\n"
        f"    if {cond}:\n"
        f"        return {task.edge_wrong!r}\n"
        f"    return {inner_name}(*args)"
    )


def _buggy_code(task: Task, weakness: str) -> str:
    if weakness == "multi_step":
        return naive_code(task.solution_key, task.function_name)
    inner = f"_impl_{task.function_name}"
    source = correct_code(task.solution_key, inner)
    if weakness == "edge_case":
        return source + "\n\n" + _edge_wrapper(task, inner)
    if weakness == "type_strict":
        return (
            source + "\n\n"
            f"def {task.function_name}(*args):\n"
            f"    return str({inner}(*args))  # wrong return type"
        )
    raise ValueError(f"unknown weakness: {weakness}")  # pragma: no cover


class SimulatedBackend:
    """Deterministic, offline backend. No API key, fully reproducible."""

    def generate(self, task: Task, config: AgentConfig, attempt: int,
                 feedback: str | None) -> Generation:
        remaining = _unmitigated(task, config)
        # Retries repair bugs only when the agent actually ran the tests
        # and was configured to use the feedback.
        if attempt > 0 and config.workflow.use_test_feedback \
                and config.tools.priority and config.tools.priority[0] == "test_runner":
            for _ in range(attempt):
                for fixable in ("edge_case", "type_strict"):
                    if fixable in remaining:
                        remaining.remove(fixable)
                        break
                else:
                    break  # only multi_step left: feedback alone won't fix it
        code = (correct_code(task.solution_key, task.function_name) if not remaining
                else _buggy_code(task, remaining[0]))
        prompt_tokens = max(1, len(config.prompt_template) // 4 + len(task.instruction) // 4)
        completion_tokens = max(1, len(code) // 4) + 120 * attempt
        return Generation(code, prompt_tokens, completion_tokens, config.model)


# ---------------------------------------------------------------------------
# Real-LLM adapter (optional, LLM-ready)
# ---------------------------------------------------------------------------

class LLMBackend:
    """OpenAI-compatible chat-completions backend.

    Not used by the MVP demo. Set ``LLM_API_KEY`` (and optionally
    ``LLM_BASE_URL`` / ``LLM_MODEL``) to try it; the runner, evaluator
    and optimizer need no changes. Raises ``RuntimeError`` when the key
    is missing so misconfiguration is loud instead of silently falling
    back to the simulation.
    """

    def __init__(self, api_key: str | None = None, base_url: str | None = None,
                 model: str | None = None) -> None:
        self.api_key = api_key or os.environ.get("LLM_API_KEY")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL",
                        "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")

    def generate(self, task: Task, config: AgentConfig, attempt: int,
                 feedback: str | None) -> Generation:
        if not self.api_key:
            raise RuntimeError("LLMBackend requires LLM_API_KEY to be set")
        messages = [
            {"role": "system", "content": config.prompt_template},
            {"role": "user", "content": task.instruction},
        ]
        if feedback:
            messages.append({"role": "user",
                             "content": f"Your previous solution failed tests:\n{feedback}\nFix it."})
        body = _json.dumps({
            "model": self.model, "temperature": config.temperature,
            "messages": messages,
        }).encode()
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body,
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = _json.loads(response.read())
        choice = payload["choices"][0]["message"]["content"]
        # Tolerate markdown fences from chat models.
        code = re.sub(r"^```(?:python)?\s*|\s*```$", "", choice.strip(), flags=re.M)
        usage = payload.get("usage", {})
        return Generation(code, usage.get("prompt_tokens", 0),
                          usage.get("completion_tokens", 0), self.model)
