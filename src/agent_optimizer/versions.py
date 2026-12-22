"""Version store, promotion, and rollback (Phase 8).

Versions are immutable JSON files. Promotion appends a new version and
moves the ``current`` pointer; rollback moves the pointer back to the
last known-good parent. Nothing rewrites history.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import AgentConfig


@dataclass
class Version:
    version_id: str
    parent_id: str | None
    config: AgentConfig
    change_description: str
    base_version_id: str | None = None
    dev_metrics: dict[str, Any] | None = None
    heldout_metrics: dict[str, Any] | None = None
    promoted: bool = True
    created_at: str = ""

    @property
    def config_hash(self) -> str:
        return self.config.config_hash

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id, "parent_id": self.parent_id,
            "config": self.config.to_dict(), "change_description": self.change_description,
            "base_version_id": self.base_version_id, "dev_metrics": self.dev_metrics,
            "heldout_metrics": self.heldout_metrics, "promoted": self.promoted,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Version":
        return cls(
            version_id=data["version_id"], parent_id=data.get("parent_id"),
            config=AgentConfig.from_dict(data["config"]),
            change_description=data.get("change_description", ""),
            base_version_id=data.get("base_version_id"), dev_metrics=data.get("dev_metrics"),
            heldout_metrics=data.get("heldout_metrics"), promoted=data.get("promoted", True),
            created_at=data.get("created_at", ""))


class VersionStore:
    def __init__(self, state_dir: str | Path) -> None:
        self.root = Path(state_dir) / "versions"
        self.root.mkdir(parents=True, exist_ok=True)
        self.pointer = self.root / "current.json"
        self.history_path = Path(state_dir) / "experiment_history.jsonl"

    # -- reads ------------------------------------------------------------
    def list_versions(self) -> list[Version]:
        versions = []
        for path in sorted(self.root.glob("v*.json")):
            versions.append(Version.from_dict(json.loads(path.read_text())))
        return versions

    def get(self, version_id: str) -> Version:
        path = self.root / f"{version_id}.json"
        if not path.exists():
            raise KeyError(f"unknown version: {version_id}")
        return Version.from_dict(json.loads(path.read_text()))

    def current_id(self) -> str | None:
        if not self.pointer.exists():
            return None
        return json.loads(self.pointer.read_text()).get("version_id")

    def current(self) -> Version | None:
        vid = self.current_id()
        return self.get(vid) if vid else None

    def last_known_good(self) -> Version | None:
        """Most recent promoted version that is not the current one."""
        versions = [v for v in self.list_versions() if v.promoted]
        if not versions:
            return None
        return versions[-2] if len(versions) > 1 else None

    # -- writes -----------------------------------------------------------
    def _next_id(self) -> str:
        existing = [v.version_id for v in self.list_versions()]
        return f"v{len(existing) + 1:03d}"

    def create_baseline(self, config: AgentConfig, dev_metrics: dict[str, Any] | None = None) -> Version:
        version = Version(version_id=self._next_id(), parent_id=None, config=config,
                          change_description="Initial baseline", dev_metrics=dev_metrics)
        return self._save(version)

    def promote(self, config: AgentConfig, change_description: str,
                dev_metrics: dict[str, Any] | None = None,
                heldout_metrics: dict[str, Any] | None = None) -> Version:
        parent = self.current()
        version = Version(version_id=self._next_id(), parent_id=parent.version_id if parent else None,
                          config=config, change_description=change_description,
                          base_version_id=parent.version_id if parent else None,
                          dev_metrics=dev_metrics, heldout_metrics=heldout_metrics)
        return self._save(version)

    def _save(self, version: Version) -> Version:
        path = self.root / f"{version.version_id}.json"
        if path.exists():  # immutability guard
            raise RuntimeError(f"version {version.version_id} already exists")
        path.write_text(json.dumps(version.to_dict(), indent=2))
        self.pointer.write_text(json.dumps({"version_id": version.version_id}))
        return version

    def rollback(self) -> Version:
        """Revert ``current`` to the last known-good parent version."""
        target = self.last_known_good()
        if target is None:
            raise RuntimeError("no previous known-good version to roll back to")
        self.pointer.write_text(json.dumps({"version_id": target.version_id}))
        self.log_event({"event": "rollback", "to_version": target.version_id,
                        "from_version": self.current_id()})
        return target

    def log_event(self, event: dict[str, Any]) -> None:
        with self.history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event) + "\n")

    def history(self) -> list[dict[str, Any]]:
        if not self.history_path.exists():
            return []
        return [json.loads(line) for line in self.history_path.read_text().splitlines() if line.strip()]
