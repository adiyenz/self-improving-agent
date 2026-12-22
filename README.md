# Self-Evaluating and Self-Improving AI Agent

A **controlled optimization system around a versioned agent** — not an agent
that rewrites and deploys itself. The loop is:

```
Benchmark → Agent runner → Trace store → Evaluator → Failure analyzer
         → Optimizer → Candidate tests → Promote or roll back
```

The optimizer may propose changes to an `AgentConfig` only (prompts, tool
descriptions/selection, workflow settings such as retries and planning).
The evaluator and the held-out benchmark are never modified by the
optimizer. Only a candidate that passes a pre-defined promotion gate is
promoted; anything else leaves the current version untouched.

## Quick start

```bash
pip install -e ".[dev]"

agent-opt init                 # create experiments/ and baseline v001
agent-opt baseline             # score the baseline on the dev set
agent-opt optimize             # run the autonomous loop (dev → gate → promote)
agent-opt status               # versions, history, trace count
agent-opt evaluate --split heldout   # validation only — never used for tuning
agent-opt rollback             # revert to the last known-good version
agent-opt report               # write experiments/report.md
```

The demo uses a **deterministic simulated backend** (no API key, fully
reproducible) over 20 dev + 10 held-out small coding tasks. A real-LLM
backend (`--backend llm`, OpenAI-compatible, set `LLM_API_KEY`) implements
the same `Backend` protocol and needs no other changes.

Typical result: baseline ≈ 5% on the dev set → the loop promotes a
test-feedback candidate and a planning candidate, reaching 100% on dev
(held-out is checked for regressions but never fed back).

## How the pieces map to the plan

| Phase | Module |
|---|---|
| 1. Scope & success criteria | `config.py` (`AgentConfig`, limits, tool allowlist), `experiments.PromotionGate` |
| 2. Benchmark | `data/dev.jsonl`, `data/heldout.jsonl`, `tasks.py` |
| 3. Runner & traces | `runner.py`, `backends.py`, `traces.py` (redaction, JSONL) |
| 4. Baseline evaluator | `evaluator.py` — subprocess sandbox, exact-output scoring |
| 5. Failure analysis | `failures.py` — taxonomy + pattern grouping from trace evidence |
| 6. Candidate generation | `optimizer.py` — bounded, one-main-change candidates with hypotheses |
| 7. Controlled experiments | `experiments.py` — dev-only testing + promotion gate + held-out finalist check |
| 8. Version / promote / roll back | `versions.py` — immutable versions, `current` pointer |
| 9. Autonomous loop | `controller.py` — stop rules: no improvement, max iterations, budget |

## Safety rules

- Optimizer edits only `AgentConfig` fields, validated against limits and
  the tool allowlist (`AgentConfig.with_changes` raises otherwise).
- Candidates are tested on the **dev set only**. The held-out set gates
  finalists once; its results are never shown to the optimizer.
- Every run stores a trace with config hash, tool calls, token/cost
  accounting, and termination reason; secrets are redacted on write.
- Adding a new tool requires a human: it is outside the optimizer's scope.

## Tests

```bash
pytest -q
```

## Layout

```
src/agent_optimizer/   package (config, tasks, backends, runner, traces,
                       evaluator, failures, optimizer, experiments,
                       versions, controller, report, cli)
data/                  dev.jsonl (20 tasks), heldout.jsonl (10 tasks)
tests/                unit + end-to-end loop tests
experiments/          created at runtime (versions/, traces.jsonl, history)
```
