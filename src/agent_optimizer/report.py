"""Markdown summary reports for humans (Phase 9 dashboard artifact).

The report is generated from stored traces and version history, so it
can be regenerated at any time without re-running anything.
"""

from __future__ import annotations

from pathlib import Path

from .tasks import load_benchmark
from .traces import TraceStore
from .versions import VersionStore


def build_report(state_dir: str | Path, data_dir: str | Path) -> str:
    versions = VersionStore(state_dir)
    store = TraceStore(state_dir)
    benchmark = load_benchmark(data_dir)
    lines = ["# Self-Improving Agent — Experiment Report", ""]
    current = versions.current()
    lines.append(f"- Current version: **{current.version_id}** ({current.config_hash})"
                 if current else "- Current version: none")
    lines.append(f"- Dev tasks: {len(benchmark['dev'])} · Held-out tasks: {len(benchmark['heldout'])}")
    lines.append(f"- Total traces: {len(store.load_all())}")
    lines.append("")
    lines.append("## Version history")
    lines.append("")
    lines.append("| Version | Parent | Change | Dev success | Cost / success |")
    lines.append("|---|---|---|---|---|")
    for version in versions.list_versions():
        metrics = version.dev_metrics or {}
        lines.append(
            f"| {version.version_id} | {version.parent_id or '—'} | "
            f"{version.change_description} | {metrics.get('success_rate', '—')} | "
            f"{metrics.get('cost_per_success_usd', '—')} |")
    lines.append("")
    lines.append("## Experiment history")
    lines.append("")
    for event in versions.history():
        lines.append(f"- `{event.get('event')}` — {event}")
    return "\n".join(lines) + "\n"


def write_report(state_dir: str | Path, data_dir: str | Path) -> Path:
    path = Path(state_dir) / "report.md"
    path.write_text(build_report(state_dir, data_dir))
    return path
