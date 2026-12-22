"""Versioned agent configuration.

An :class:`AgentConfig` is the *only* thing the optimizer is allowed to
change. The evaluator and the benchmark live outside this type, which is
what enforces the safety rule: the optimizer may propose changes, but it
cannot touch scoring or tasks.

Configs are immutable in practice: :meth:`AgentConfig.with_changes`
returns a new config and recomputes the content hash.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field, fields, asdict
from typing import Any, Mapping

# Tool allowlist for the MVP. Adding a new tool is a human decision, not
# something the optimizer may do on its own.
ALLOWED_TOOLS: tuple[str, ...] = ("test_runner", "python_exec", "guess_submit")

# Resource limits (Phase 1). Candidates that breach these are rejected
# before they are ever evaluated.
DEFAULT_LIMITS: dict[str, Any] = {
    "max_steps_per_run": 5,
    "max_retries": 3,
    "max_planning_steps": 3,
    "max_tokens_per_run": 20_000,
    "max_cost_per_task_usd": 0.05,
    "timeout_seconds": 10,
}


@dataclass
class WorkflowSettings:
    """How the agent plans, retries, and uses tool feedback."""

    planning_steps: int = 0          # 0 = no explicit planning pass
    max_steps: int = 3               # attempt budget per run
    retries: int = 0                 # extra attempts after a failed test run
    use_test_feedback: bool = False  # revise the code using test results?

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ToolConfig:
    """Tool allowlist, selection order, and the descriptions the agent sees."""

    allowed: list[str] = field(default_factory=lambda: list(ALLOWED_TOOLS))
    # First entry is the primary verification tool the agent uses.
    priority: list[str] = field(default_factory=lambda: ["guess_submit", "test_runner"])
    descriptions: dict[str, str] = field(default_factory=lambda: {
        "test_runner": "Runs the task tests against a candidate solution.",
        "python_exec": "Executes Python code in a sandbox and returns stdout.",
        "guess_submit": "Submits the candidate solution without testing it.",
    })

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentConfig:
    """Complete, versionable description of one agent version."""

    prompt_template: str = (
        "Write a Python function that solves the task. "
        "Return only the function code."
    )
    tools: ToolConfig = field(default_factory=ToolConfig)
    workflow: WorkflowSettings = field(default_factory=WorkflowSettings)
    model: str = "simulated-v1"
    temperature: float = 0.0
    price_per_1k_tokens_usd: float = 0.002
    limits: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_LIMITS))

    # -- serialisation ---------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_template": self.prompt_template,
            "tools": self.tools.to_dict(),
            "workflow": self.workflow.to_dict(),
            "model": self.model,
            "temperature": self.temperature,
            "price_per_1k_tokens_usd": self.price_per_1k_tokens_usd,
            "limits": dict(self.limits),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AgentConfig":
        return cls(
            prompt_template=data["prompt_template"],
            tools=ToolConfig(**data["tools"]),
            workflow=WorkflowSettings(**data["workflow"]),
            model=data.get("model", "simulated-v1"),
            temperature=data.get("temperature", 0.0),
            price_per_1k_tokens_usd=data.get("price_per_1k_tokens_usd", 0.002),
            limits=dict(data.get("limits", DEFAULT_LIMITS)),
        )

    @property
    def config_hash(self) -> str:
        """Stable content hash (canonical JSON, sorted keys)."""
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    # -- bounded mutation -------------------------------------------------
    def with_changes(self, changes: Mapping[str, Any]) -> "AgentConfig":
        """Return a *new* config with ``changes`` applied and validated.

        Supported keys: ``prompt_template``, ``workflow`` (dict, merged),
        ``tools`` (dict, merged), ``model``, ``temperature``. Anything
        else raises ``ValueError`` so an optimizer bug can never smuggle
        in an out-of-scope edit.
        """
        new = copy.deepcopy(self)
        for key, value in changes.items():
            if key == "prompt_template":
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("prompt_template must be a non-empty string")
                new.prompt_template = value
            elif key == "workflow":
                if not isinstance(value, Mapping):
                    raise ValueError("workflow changes must be a mapping")
                for field_name, field_value in value.items():
                    if field_name not in {f.name for f in fields(WorkflowSettings)}:
                        raise ValueError(f"unknown workflow field: {field_name!r}")
                    setattr(new.workflow, field_name, field_value)
            elif key == "tools":
                if not isinstance(value, Mapping):
                    raise ValueError("tools changes must be a mapping")
                for field_name, field_value in value.items():
                    if field_name not in {f.name for f in fields(ToolConfig)}:
                        raise ValueError(f"unknown tools field: {field_name!r}")
                    setattr(new.tools, field_name, field_value)
            elif key in ("model", "temperature"):
                setattr(new, key, value)
            else:
                raise ValueError(f"change outside the optimizer's scope: {key!r}")
        new.validate()
        return new

    def validate(self) -> None:
        """Enforce Phase-1 limits and the tool allowlist."""
        w, t = self.workflow, self.tools
        if not (0 <= w.planning_steps <= self.limits["max_planning_steps"]):
            raise ValueError("planning_steps out of bounds")
        if not (1 <= w.max_steps <= self.limits["max_steps_per_run"]):
            raise ValueError("max_steps out of bounds")
        if not (0 <= w.retries <= self.limits["max_retries"]):
            raise ValueError("retries out of bounds")
        if not set(t.allowed) <= set(ALLOWED_TOOLS):
            raise ValueError(f"tools outside allowlist: {set(t.allowed) - set(ALLOWED_TOOLS)}")
        if not t.priority or not set(t.priority) <= set(t.allowed):
            raise ValueError("tool priority must be a non-empty subset of allowed tools")
        if not (0.0 <= self.temperature <= 2.0):
            raise ValueError("temperature out of bounds")


def diff_configs(base: AgentConfig, candidate: AgentConfig) -> dict[str, Any]:
    """Human/JSON-readable diff of the fields that changed."""
    diff: dict[str, Any] = {}
    for key in ("prompt_template", "model", "temperature", "price_per_1k_tokens_usd"):
        if getattr(base, key) != getattr(candidate, key):
            diff[key] = {"from": getattr(base, key), "to": getattr(candidate, key)}
    for section in ("tools", "workflow"):
        b, c = getattr(base, section).to_dict(), getattr(candidate, section).to_dict()
        changed = {k: {"from": b[k], "to": c[k]} for k in b if b[k] != c[k]}
        if changed:
            diff[section] = changed
    return diff
