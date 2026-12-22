"""Benchmark task schema and loading (Phase 2).

Tasks live in JSONL files so the benchmark can be audited independently
of the code. The optimizer never writes to these files: held-out tasks
are read only by the finalist check.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

# What a task can be weak at. The simulated backend uses these to decide
# which failure mode a given configuration will exhibit; the failure
# analyzer maps the same concepts back to the public taxonomy.
WEAKNESS_KINDS = ("edge_case", "multi_step", "type_strict")


@dataclass(frozen=True)
class TestCase:
    args: tuple[Any, ...]
    expected: Any

    def to_dict(self) -> dict[str, Any]:
        return {"args": list(self.args), "expected": self.expected}


@dataclass(frozen=True)
class Task:
    id: str
    split: str  # "dev" or "heldout"
    category: str
    title: str
    instruction: str
    function_name: str
    solution_key: str
    weaknesses: tuple[str, ...] = ()
    edge_trigger: str | None = None    # empty_seq | zero | negative | below_two
    edge_wrong: Any = None             # deliberately wrong answer on the trigger
    tests: tuple[TestCase, ...] = ()

    def __post_init__(self) -> None:
        if self.split not in ("dev", "heldout"):
            raise ValueError(f"unknown split: {self.split!r}")
        unknown = set(self.weaknesses) - set(WEAKNESS_KINDS)
        if unknown:
            raise ValueError(f"task {self.id}: unknown weaknesses {unknown}")
        if "edge_case" in self.weaknesses and self.edge_trigger is None:
            raise ValueError(f"task {self.id}: edge_case weakness needs edge_trigger")
        if not self.tests:
            raise ValueError(f"task {self.id}: needs at least one test")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Task":
        return cls(
            id=data["id"], split=data["split"], category=data["category"],
            title=data["title"], instruction=data["instruction"],
            function_name=data["function_name"], solution_key=data["solution_key"],
            weaknesses=tuple(data.get("weaknesses", [])),
            edge_trigger=data.get("edge_trigger"),
            edge_wrong=data.get("edge_wrong"),
            tests=tuple(TestCase(tuple(t["args"]), t["expected"]) for t in data["tests"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "split": self.split, "category": self.category,
            "title": self.title, "instruction": self.instruction,
            "function_name": self.function_name, "solution_key": self.solution_key,
            "weaknesses": list(self.weaknesses),
            "edge_trigger": self.edge_trigger, "edge_wrong": self.edge_wrong,
            "tests": [t.to_dict() for t in self.tests],
        }


def load_tasks(path: str | Path) -> list[Task]:
    """Load and validate one JSONL benchmark file."""
    tasks: list[Task] = []
    for lineno, line in enumerate(Path(path).read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            tasks.append(Task.from_dict(json.loads(line)))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{lineno}: invalid task: {exc}") from exc
    if not tasks:
        raise ValueError(f"{path}: no tasks found")
    return tasks


def load_benchmark(data_dir: str | Path) -> dict[str, list[Task]]:
    """Load ``dev.jsonl`` and ``heldout.jsonl`` from a data directory."""
    data_dir = Path(data_dir)
    return {
        "dev": load_tasks(data_dir / "dev.jsonl"),
        "heldout": load_tasks(data_dir / "heldout.jsonl"),
    }


def default_data_dir() -> Path:
    """``data/`` next to the installed package source tree."""
    return Path(__file__).resolve().parents[2] / "data"


def tasks_by_id(tasks: Iterable[Task]) -> dict[str, Task]:
    return {t.id: t for t in tasks}
