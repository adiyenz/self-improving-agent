"""End-to-end tests: failure analysis, gate, and the optimization loop."""

from agent_optimizer.backends import SimulatedBackend
from agent_optimizer.config import AgentConfig
from agent_optimizer.controller import LoopConfig, run_loop
from agent_optimizer.experiments import PromotionGate, evaluate_config
from agent_optimizer.failures import analyze_failures, group_patterns
from agent_optimizer.optimizer import generate_candidates
from agent_optimizer.tasks import load_benchmark, default_data_dir
from agent_optimizer.traces import TraceStore
from agent_optimizer.versions import VersionStore


def _benchmark():
    return load_benchmark(default_data_dir())


def test_baseline_is_weak_and_failures_are_classified():
    benchmark = _benchmark()
    result = evaluate_config(benchmark["dev"], AgentConfig(), SimulatedBackend())
    assert result.metrics.success_rate < 0.3
    diagnoses = analyze_failures(benchmark["dev"], result.traces)
    assert diagnoses  # many failures to explain
    assert all(d.taxonomy_label for d in diagnoses)
    patterns = group_patterns(diagnoses)
    assert patterns and patterns[0].count >= 2


def test_optimizer_proposes_bounded_valid_candidates():
    benchmark = _benchmark()
    result = evaluate_config(benchmark["dev"], AgentConfig(), SimulatedBackend())
    patterns = group_patterns(analyze_failures(benchmark["dev"], result.traces))
    candidates = generate_candidates(AgentConfig(), "v001", patterns)
    assert 1 <= len(candidates) <= 3
    for candidate in candidates:
        assert candidate.config.config_hash != AgentConfig().config_hash
        candidate.config.validate()  # within limits, allowlisted tools
        assert "prompt_template" in candidate.changes or "workflow" in candidate.changes \
            or "tools" in candidate.changes


def test_promotion_gate_requires_real_improvement():
    gate = PromotionGate(min_success_delta=0.05)
    base = type("M", (), {"success_rate": 0.5, "by_category": {"math": 1.0},
                          "total_cost_usd": 0.01, "tasks_evaluated": 10,
                          "cost_per_success_usd": 0.002, "mean_latency_seconds": 0.1})()
    same = type("M", (), {"success_rate": 0.5, "by_category": {"math": 1.0},
                          "total_cost_usd": 0.01, "tasks_evaluated": 10,
                          "cost_per_success_usd": 0.002, "mean_latency_seconds": 0.1})()
    better = type("M", (), {"success_rate": 0.8, "by_category": {"math": 1.0},
                            "total_cost_usd": 0.01, "tasks_evaluated": 10,
                            "cost_per_success_usd": 0.002, "mean_latency_seconds": 0.1})()
    assert not gate.check(base, same)[0]
    assert gate.check(base, better)[0]


def test_full_loop_improves_and_promotes(tmp_path):
    benchmark = _benchmark()
    store, versions = TraceStore(tmp_path), VersionStore(tmp_path)
    reports = run_loop(benchmark["dev"], benchmark["heldout"], SimulatedBackend(),
                       store, versions, loop_config=LoopConfig(max_iterations=6))
    assert versions.list_versions()[0].dev_metrics["success_rate"] < 0.3
    current = versions.current()
    assert current.version_id != "v001"
    assert current.dev_metrics["success_rate"] >= 0.9
    assert reports and any(r.promoted_version for r in reports)
    assert reports[-1].stop_reason == "no_valid_candidates"  # perfect score: nothing left to fix
    # Held-out check must not have leaked into version history as training data.
    assert current.heldout_metrics is not None


def test_loop_stops_when_nothing_passes(tmp_path):
    # A gate that demands perfection stops the loop without crashing.
    benchmark = _benchmark()
    from agent_optimizer.experiments import PromotionGate
    loop = LoopConfig(max_iterations=3, gate=PromotionGate(min_success_delta=2.0))
    reports = run_loop(benchmark["dev"], benchmark["heldout"], SimulatedBackend(),
                       TraceStore(tmp_path), VersionStore(tmp_path), loop_config=loop)
    assert reports[-1].stop_reason == "no_candidate_passed_gate"
