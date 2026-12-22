"""Structured trace storage (Phase 3).

Every run appends one JSON record to ``traces.jsonl``. Traces carry
enough to reproduce and inspect a run: task + run ids, config version
and hash, messages, tool calls with arguments and results, final code,
outcome, token/cost accounting, latency, and termination reason.
Secrets are redacted before anything is written to disk.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

_SENSITIVE = re.compile(
    r"(?i)(api[_-]?key|password|secret|token|authorization)\s*[:=]\s*[\"']?[^\s\"']+")
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)


def redact(value: Any) -> Any:
    """Best-effort redaction of secrets in strings nested in dicts/lists."""
    if isinstance(value, str):
        return _UUID.sub("<redacted-id>", _SENSITIVE.sub(r"\1=<redacted>", value))
    if isinstance(value, dict):
        out = {}
        for key, val in value.items():
            out[key] = "<redacted>" if re.search(r"(?i)api[_-]?key|password|secret", str(key)) else redact(val)
        return out
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    attempt: int = 0


@dataclass
class Trace:
    run_id: str
    task_id: str
    split: str
    config_hash: str
    version_id: str | None
    model: str
    prompt_template: str
    tool_config: dict[str, Any]
    workflow: dict[str, Any]
    messages: list[dict[str, str]] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    final_code: str = ""
    outcome: str = "unknown"          # success | tests_failed | timeout | error
    passed_tests: int = 0
    total_tests: int = 0
    failed_tests: list[dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_seconds: float = 0.0
    termination_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["tool_calls"] = [asdict(c) for c in self.tool_calls]
        return redact(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Trace":
        data = dict(data)
        data["tool_calls"] = [ToolCall(**c) for c in data.get("tool_calls", [])]
        return cls(**data)


class TraceStore:
    """Append-only JSONL store; one file per experiment state directory."""

    def __init__(self, state_dir: str | Path) -> None:
        self.state_dir = Path(state_dir)
        self.path = self.state_dir / "traces.jsonl"
        self.state_dir.mkdir(parents=True, exist_ok=True)

    def append(self, trace: Trace) -> Trace:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(trace.to_dict()) + "\n")
        return trace

    def load_all(self) -> list[Trace]:
        if not self.path.exists():
            return []
        return [Trace.from_dict(json.loads(line)) for line in
                self.path.read_text().splitlines() if line.strip()]

    def for_task(self, task_id: str) -> list[Trace]:
        return [t for t in self.load_all() if t.task_id == task_id]

    def for_version(self, version_id: str) -> list[Trace]:
        return [t for t in self.load_all() if t.version_id == version_id]

    def reset(self) -> None:
        if self.path.exists():
            self.path.unlink()
