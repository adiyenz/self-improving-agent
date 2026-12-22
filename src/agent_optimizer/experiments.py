"""Controlled candidate experiments and the promotion gate (Phase 7).

Candidates are always tested on the development set under identical
conditions. A candidate is promoted only if it passes every gate check;
the held-out set is used solely as a finalist sanity check and its
results are never fed back into candidate generation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .config import AgentConfig
from .evaluator import Metrics, compute_metrics_for_tasks
from .runner import run_suite
from .tasks import Task
from .traces import TraceStore
from .backends import Backend


@dataclass
class PromotionGate:
    min_success_delta: float = 0.05      # must beat current by at least this
    max_category_regression: float = 0.10  # no category may drop by more than this
    max_cost_per_task_usd: float = 0.05
    max_cost_per_success_usd: float | None = 0.05
    max_mean_latency_seconds: float = 5.0

    def check(self, baseline: Metrics, candidate: Metrics) -> tuple[bool, list[str]]:
        reasons: list[str] = []
        delta = candidate.success_rate - baseline.success_rate
        if delta < self.min_success_delta:
            reasons.append(f"success delta {delta:+.3f} < required {self.min_success_delta:+.3f}")
        for category, rate in candidate.by_category.items():
            drop = baseline.by_category.get(category, 0.0) - rate
            if drop > self.max_category_regression:
                reasons.append(f"category {category!r} regressed by {drop:.3f}")
        if candidate.tasks_evaluated and candidate.total_cost_usd / candidate.tasks_evaluated > self.max_cost_per_task_usd:
            reasons.append("cost per task exceeds limit")
        if (self.max_cost_per_success_usd is not None and candidate.cost_per_success_usd is not None
                and candidate.cost_per_success_usd > self.max_cost_per_success_usd):
            reasons.append(f"cost per success {candidate.cost_per_success_usd} exceeds limit")
        if candidate.mean_latency_seconds > self.max_mean_latency_seconds:
            reasons.append("mean latency exceeds limit")
        return (not reasons, reasons)


@dataclass
class ExperimentResult:
    config_hash: str
    split: str
    metrics: Metrics
    traces: list[Any]

    def to_dict(self) -> dict[str, Any]:
        return {"config_hash": self.config_hash, "split": self.split,
                "metrics": self.metrics.to_dict()}


def evaluate_config(tasks: list[Task], config: AgentConfig, backend: Backend,
                    store: TraceStore | None = None, version_id: str | None = None,
                    split: str = "dev") -> ExperimentResult:
    """Run and score ``config`` on ``tasks``; traces are stored if given."""
    traces = run_suite(tasks, config, backend, store=store, version_id=version_id)
    return ExperimentResult(
        config_hash=config.config_hash, split=split,
        metrics=compute_metrics_for_tasks(split, tasks, traces), traces=traces)
