"""Candidate generation (Phase 6).

The optimizer turns recurring-failure reports into a small number of
bounded, one-main-change-at-a-time candidates. It only ever produces
:class:`AgentConfig` edits — never evaluator or benchmark edits — and
every candidate records the failure pattern it targets, a hypothesis,
and its expected benefits/costs so a human can audit why it exists.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .config import AgentConfig, diff_configs
from .failures import FailurePattern


@dataclass
class Candidate:
    base_version_id: str | None
    base_hash: str
    changes: dict[str, Any]           # applied via AgentConfig.with_changes
    target_pattern: str
    hypothesis: str
    expected_benefit: str
    expected_cost: str
    diff: dict[str, Any]
    config: AgentConfig = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        data = {k: v for k, v in asdict(self).items() if k != "config"}
        data["config_hash"] = self.config.config_hash
        return data


def _make(base: AgentConfig, version_id: str | None, changes: dict[str, Any],
          pattern: str, hypothesis: str, benefit: str, cost: str) -> Candidate | None:
    try:
        config = base.with_changes(changes)
    except ValueError:
        return None  # out-of-bounds candidate: drop it, never evaluate it
    if config.config_hash == base.config_hash:
        return None  # no-op candidate (change already present): never evaluate it
    return Candidate(
        base_version_id=version_id, base_hash=base.config_hash, changes=changes,
        target_pattern=pattern, hypothesis=hypothesis, expected_benefit=benefit,
        expected_cost=cost, diff=diff_configs(base, config), config=config)


def _prompt_with(base: AgentConfig, instruction: str) -> str:
    if instruction in base.prompt_template:
        return base.prompt_template  # already present: not a real change
    return f"{base.prompt_template}\n- {instruction}"


def generate_candidates(base: AgentConfig, base_version_id: str | None,
                       patterns: list[FailurePattern], max_candidates: int = 3) -> list[Candidate]:
    """Propose candidates for the most common failure patterns first."""
    candidates: list[Candidate] = []
    seen: set[str] = set()

    def add(changes: dict[str, Any], pattern: str, hypothesis: str, benefit: str, cost: str) -> None:
        key = repr(sorted(changes.items()))
        if key in seen or len(candidates) >= max_candidates:
            return
        cand = _make(base, base_version_id, changes, pattern, hypothesis, benefit, cost)
        if cand is not None:
            candidates.append(cand)
            seen.add(key)

    for pattern in patterns:
        name = pattern.pattern
        if name == "no_verification":
            add({"tools": {"priority": ["test_runner", "python_exec", "guess_submit"],
                           "descriptions": {"test_runner":
                               "Runs the task tests against a candidate solution. "
                               "Always run this before submitting."}},
                 "workflow": {"retries": 2, "use_test_feedback": True, "max_steps": 3}},
                name,
                "The agent never checks its work; making test_runner the primary tool "
                "and enabling a feedback-retry loop should catch most failures.",
                "Higher success on tasks whose first attempt is buggy.",
                "Extra test_runner calls add latency and tokens per attempt.")
        elif name == "edge_case_miss":
            new_prompt = _prompt_with(
                base, "Always handle edge cases: empty inputs, zero, negative and "
                      "boundary values, and single-element inputs.")
            if new_prompt == base.prompt_template:
                continue  # already tried by an earlier version
            add({"prompt_template": new_prompt}, name,
                "Edge-trigger failures cluster on empty/zero/boundary inputs the "
                "prompt never mentioned.",
                "First attempts pass edge-case tests without needing retries.",
                "Slightly longer prompt; negligible token cost.")
        elif name == "partial_solution":
            add({"workflow": {"planning_steps": 2}}, name,
                "Partial solutions do the first step only; a planning pass should "
                "decompose multi-step tasks before coding.",
                "First attempts handle multi-step tasks fully.",
                "Planning adds tokens per run.")
        elif name == "type_mismatch":
            new_prompt = _prompt_with(
                base, "Return exactly the type specified in the task (e.g. int, float, "
                      "bool, str, list); never stringify numeric results.")
            if new_prompt == base.prompt_template:
                continue
            add({"prompt_template": new_prompt}, name,
                "Failures return strings where numbers are expected; stating the "
                "return-type rule should fix the first attempt.",
                "First attempts pass type-sensitive tasks.",
                "Slightly longer prompt; negligible token cost.")
        elif name == "feedback_ignored":
            add({"workflow": {"retries": 2, "use_test_feedback": True, "max_steps": 3},
                 "tools": {"priority": ["test_runner", "python_exec", "guess_submit"]}},
                name,
                "Retries exist but feedback is not used; enabling it should let "
                "the agent repair edge-case and type bugs.",
                "Repairs repairable first-attempt bugs on retry.",
                "Up to 2 extra attempts: higher token and latency cost.")
        elif name == "syntax_error":
            new_prompt = _prompt_with(
                base, "Write syntactically valid Python and check the code before submitting.")
            if new_prompt == base.prompt_template:
                continue
            add({"prompt_template": new_prompt}, name,
                "Generated code failed to parse.",
                "Fewer syntax-error failures.",
                "Slightly longer prompt.")
        # timeout / general_failure: no safe bounded fix is known; skip.
    return candidates[:max_candidates]
