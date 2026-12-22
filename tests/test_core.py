"""Core unit tests: config bounds, sandbox evaluation, traces, versions."""

import pytest

from agent_optimizer.config import AgentConfig, diff_configs
from agent_optimizer.evaluator import execute_code
from agent_optimizer.tasks import load_benchmark, default_data_dir
from agent_optimizer.traces import TraceStore, redact
from agent_optimizer.versions import VersionStore


def test_config_hash_is_stable_and_changes_with_edits():
    a, b = AgentConfig(), AgentConfig()
    assert a.config_hash == b.config_hash
    assert a.with_changes({"workflow": {"retries": 1}}).config_hash != a.config_hash


def test_with_changes_rejects_out_of_scope_and_out_of_bounds():
    with pytest.raises(ValueError):
        AgentConfig().with_changes({"evaluator": {}})  # not optimizable
    with pytest.raises(ValueError):
        AgentConfig().with_changes({"workflow": {"retries": 99}})
    with pytest.raises(ValueError):
        AgentConfig().with_changes({"tools": {"allowed": ["shell"]}})


def test_diff_configs_reports_only_changes():
    base = AgentConfig()
    diff = diff_configs(base, base.with_changes({"workflow": {"retries": 2}}))
    assert diff == {"workflow": {"retries": {"from": 0, "to": 2}}}


def test_execute_code_passes_and_rejects_bad_code():
    benchmark = load_benchmark(default_data_dir())
    task = benchmark["dev"][0]  # sum_evens
    good = execute_code("def sum_evens(nums):\n    return sum(n for n in nums if n % 2 == 0)", task)
    assert good.all_passed
    bad = execute_code("def sum_evens(nums):\n    return 1", task)
    assert not bad.all_passed and len(bad.failed) >= 1
    broken = execute_code("def sum_evens(nums:\n    pass", task)
    assert broken.syntax_error


def test_redaction_hides_secrets():
    assert "sk-123" not in str(redact({"api_key": "sk-123", "note": "api_key=sk-123"}))
    assert redact({"password": "hunter2"}) == {"password": "<redacted>"}


def test_version_store_promotion_and_rollback(tmp_path):
    store = VersionStore(tmp_path)
    v1 = store.create_baseline(AgentConfig())
    assert store.current_id() == v1.version_id
    v2 = store.promote(AgentConfig().with_changes({"workflow": {"retries": 1}}), "test change")
    assert store.current_id() == v2.version_id
    rolled = store.rollback()
    assert rolled.version_id == v1.version_id
    assert store.current_id() == v1.version_id
    assert len(store.list_versions()) == 2  # history is immutable


def test_trace_store_round_trip(tmp_path):
    from agent_optimizer.runner import run_task
    from agent_optimizer.backends import SimulatedBackend

    benchmark = load_benchmark(default_data_dir())
    store = TraceStore(tmp_path)
    result = run_task(benchmark["dev"][3], AgentConfig(), SimulatedBackend(), store=store)
    assert result.success
    loaded = store.load_all()
    assert len(loaded) == 1 and loaded[0].task_id == "dev-004"
    assert loaded[0].config_hash == AgentConfig().config_hash
