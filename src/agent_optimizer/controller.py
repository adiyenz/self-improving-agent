"""Autonomous feedback-loop controller (Phase 9).

Runs the full loop — evaluate, analyse, propose, test, promote — with
stop rules for: no passing candidate, maximum iterations, and the
cumulative token/cost budget. Promotion still requires the Phase-7
gate (plus an optional held-out finalist check); the controller never
bypasses it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .backends import Backend, SimulatedBackend
from .config import AgentConfig
from .evaluator import Metrics
from .experiments import PromotionGate, evaluate_config
from .failures import analyze_failures, group_patterns
from .optimizer import generate_candidates
from .tasks import Task
from .traces import TraceStore
from .versions import VersionStore


@dataclass
class LoopConfig:
    max_iterations: int = 6
    max_candidates_per_iteration: int = 3
    max_total_tokens: int = 500_000
    max_total_cost_usd: float = 10.0
    heldout_check: bool = True
    heldout_regression_limit: float = 0.10
    gate: PromotionGate = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.gate is None:
            self.gate = PromotionGate()


@dataclass
class IterationReport:
    iteration: int
    base_version: str | None
    baseline_success: float
    candidates_tested: int
    promoted_version: str | None
    promoted_success: float | None
    stop_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_loop(dev_tasks: list[Task], heldout_tasks: list[Task], backend: Backend,
             store: TraceStore, versions: VersionStore, loop_config: LoopConfig | None = None,
             initial_config: AgentConfig | None = None) -> list[IterationReport]:
    """Run the optimization loop until a stop rule fires."""
    loop = loop_config or LoopConfig()
    current = versions.current()
    if current is None:
        initial_config = initial_config or AgentConfig()
        baseline = evaluate_config(dev_tasks, initial_config, backend, store=store,
                                   version_id=None, split="dev")
        current = versions.create_baseline(initial_config, dev_metrics=baseline.metrics.to_dict())
        versions.log_event({"event": "baseline", "version": current.version_id,
                            "success_rate": baseline.metrics.success_rate})
        current_metrics = baseline.metrics
        current_traces = baseline.traces
    else:
        current_metrics = evaluate_config(dev_tasks, current.config, backend, store=store,
                                          version_id=current.version_id, split="dev").metrics
        current_traces = store.for_version(current.version_id) or []
        if not current_traces:  # re-evaluate so failure analysis has traces
            current_traces = evaluate_config(dev_tasks, current.config, backend,
                                             store=store, version_id=current.version_id,
                                             split="dev").traces

    reports: list[IterationReport] = []
    total_tokens = total_cost = 0.0
    heldout_baseline: Metrics | None = None

    for iteration in range(1, loop.max_iterations + 1):
        diagnoses = analyze_failures(dev_tasks, current_traces)
        patterns = group_patterns(diagnoses)
        candidates = generate_candidates(current.config, current.version_id, patterns,
                                         max_candidates=loop.max_candidates_per_iteration)
        if not candidates:
            reports.append(IterationReport(iteration, current.version_id,
                                            current_metrics.success_rate, 0, None, None,
                                            stop_reason="no_valid_candidates"))
            break

        best = None  # (candidate, result)
        tested = 0
        for candidate in candidates:
            result = evaluate_config(dev_tasks, candidate.config, backend, store=store,
                                     version_id=current.version_id, split="dev")
            tested += 1
            total_tokens += result.metrics.total_tokens
            total_cost += result.metrics.total_cost_usd
            passed, reasons = loop.gate.check(current_metrics, result.metrics)
            versions.log_event({"event": "candidate_tested",
                                "iteration": iteration,
                                "base_version": current.version_id,
                                "candidate_hash": candidate.config.config_hash,
                                "target_pattern": candidate.target_pattern,
                                "success_rate": result.metrics.success_rate,
                                "gate_passed": passed, "gate_reasons": reasons,
                                "diff": candidate.diff})
            if passed and (best is None or result.metrics.success_rate > best[1].metrics.success_rate
                           or (result.metrics.success_rate == best[1].metrics.success_rate
                               and result.metrics.total_cost_usd < best[1].metrics.total_cost_usd)):
                best = (candidate, result)
            if total_tokens > loop.max_total_tokens or total_cost > loop.max_total_cost_usd:
                break

        if total_tokens > loop.max_total_tokens or total_cost > loop.max_total_cost_usd:
            reports.append(IterationReport(iteration, current.version_id,
                                           current_metrics.success_rate, tested, None, None,
                                           stop_reason="budget_exceeded"))
            break
        if best is None:
            reports.append(IterationReport(iteration, current.version_id,
                                           current_metrics.success_rate, tested, None, None,
                                           stop_reason="no_candidate_passed_gate"))
            break

        candidate, result = best
        if loop.heldout_check:
            if heldout_baseline is None:
                heldout_baseline = evaluate_config(heldout_tasks, current.config, backend,
                                                   store=store, version_id=current.version_id,
                                                   split="heldout").metrics
            heldout = evaluate_config(heldout_tasks, candidate.config, backend, store=store,
                                      version_id=current.version_id, split="heldout")
            if heldout.metrics.success_rate + loop.heldout_regression_limit < heldout_baseline.success_rate:
                versions.log_event({"event": "heldout_rejected", "candidate_hash": candidate.config.config_hash,
                                    "heldout_success": heldout.metrics.success_rate,
                                    "baseline_heldout": heldout_baseline.success_rate})
                reports.append(IterationReport(iteration, current.version_id,
                                               current_metrics.success_rate, tested, None, None,
                                               stop_reason="heldout_regression"))
                break
        current = versions.promote(
            candidate.config,
            change_description=f"Fix {candidate.target_pattern}: {candidate.hypothesis}",
            dev_metrics=result.metrics.to_dict(),
            heldout_metrics=heldout.metrics.to_dict() if loop.heldout_check else None)
        versions.log_event({"event": "promoted", "version": current.version_id,
                            "success_rate": result.metrics.success_rate,
                            "target_pattern": candidate.target_pattern})
        reports.append(IterationReport(iteration, current.version_id,
                                       current_metrics.success_rate, tested,
                                       current.version_id, result.metrics.success_rate))
        current_metrics, current_traces = result.metrics, result.traces
    return reports
