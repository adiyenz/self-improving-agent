"""Command-line interface.

    agent-opt init
    agent-opt baseline
    agent-opt optimize --iterations 6
    agent-opt status
    agent-opt evaluate --split heldout
    agent-opt rollback
    agent-opt report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .backends import LLMBackend, SimulatedBackend
from .config import AgentConfig
from .controller import LoopConfig, run_loop
from .evaluator import compute_metrics_for_tasks
from .experiments import evaluate_config
from .failures import analyze_failures, group_patterns
from .report import write_report
from .runner import run_task
from .tasks import default_data_dir, load_benchmark
from .traces import TraceStore
from .versions import VersionStore


def _backend(name: str):
    if name == "llm":
        return LLMBackend()
    return SimulatedBackend()


def _context(args) -> tuple[dict, TraceStore, VersionStore]:
    benchmark = load_benchmark(args.data_dir)
    return benchmark, TraceStore(args.state_dir), VersionStore(args.state_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent-opt", description="Self-evaluating, self-improving agent optimizer")
    parser.add_argument("--state-dir", default="experiments", help="where versions, traces and history live")
    parser.add_argument("--data-dir", default=str(default_data_dir()), help="benchmark JSONL directory")
    parser.add_argument("--backend", default="simulated", choices=["simulated", "llm"])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="create state directories and a baseline version")
    sub.add_parser("baseline", help="evaluate the current/baseline config on the dev set")
    opt = sub.add_parser("optimize", help="run the autonomous optimization loop")
    opt.add_argument("--iterations", type=int, default=6)
    opt.add_argument("--max-total-tokens", type=int, default=500_000)
    opt.add_argument("--no-heldout-check", action="store_true")
    sub.add_parser("status", help="show current version and experiment history")
    ev = sub.add_parser("evaluate", help="evaluate the current version on a split")
    ev.add_argument("--split", default="dev", choices=["dev", "heldout"])
    rb = sub.add_parser("rollback", help="revert to the last known-good version")
    sub.add_parser("report", help="write experiments/report.md")
    rn = sub.add_parser("run", help="run one task and print its trace")
    rn.add_argument("--task-id", required=True)
    rn.add_argument("--split", default="dev", choices=["dev", "heldout"])

    args = parser.parse_args(argv)
    benchmark, store, versions = _context(args)
    backend = _backend(args.backend)

    if args.command == "init":
        if versions.current() is None:
            versions.create_baseline(AgentConfig())
            print("Created baseline version v001")
        else:
            print(f"Already initialised: current is {versions.current_id()}")
        return 0

    if args.command == "baseline":
        config = versions.current().config if versions.current() else AgentConfig()
        result = evaluate_config(benchmark["dev"], config, backend, store=store,
                                 version_id=versions.current_id(), split="dev")
        print(json.dumps(result.metrics.to_dict(), indent=2))
        return 0

    if args.command == "optimize":
        reports = run_loop(benchmark["dev"], benchmark["heldout"], backend, store, versions,
                           loop_config=LoopConfig(
                               max_iterations=args.iterations,
                               max_total_tokens=args.max_total_tokens,
                               heldout_check=not args.no_heldout_check))
        for report in reports:
            print(json.dumps(report.to_dict()))
        print(f"Current version: {versions.current_id()}")
        return 0

    if args.command == "status":
        current = versions.current()
        print(f"current: {current.version_id} ({current.config_hash})" if current else "current: none")
        for version in versions.list_versions():
            print(f"  {version.version_id} parent={version.parent_id} "
                  f"dev_success={version.dev_metrics.get('success_rate') if version.dev_metrics else '—'} "
                  f"— {version.change_description}")
        print(f"traces: {len(store.load_all())} · history events: {len(versions.history())}")
        return 0

    if args.command == "evaluate":
        current = versions.current()
        if current is None:
            print("no version yet — run `agent-opt init` first")
            return 1
        tasks = benchmark[args.split]
        result = evaluate_config(tasks, current.config, backend, store=store,
                                 version_id=current.version_id, split=args.split)
        print(json.dumps(result.metrics.to_dict(), indent=2))
        diagnoses = analyze_failures(tasks, result.traces)
        for pattern in group_patterns(diagnoses):
            print(f"  failure pattern {pattern.pattern}: {pattern.count} "
                  f"({pattern.taxonomy_label}) tasks={pattern.task_ids}")
        return 0

    if args.command == "rollback":
        target = versions.rollback()
        print(f"Rolled back to {target.version_id}")
        return 0

    if args.command == "report":
        print(f"Wrote {write_report(args.state_dir, args.data_dir)}")
        return 0

    if args.command == "run":
        task = next((t for t in benchmark[args.split] if t.id == args.task_id), None)
        if task is None:
            print(f"task not found: {args.task_id}")
            return 1
        config = versions.current().config if versions.current() else AgentConfig()
        result = run_task(task, config, backend, store=store, version_id=versions.current_id())
        print(json.dumps(result.trace.to_dict(), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
