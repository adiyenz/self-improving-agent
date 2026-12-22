"""Self-evaluating and self-improving AI agent (controlled optimization).

The optimizer may propose changes to an :class:`AgentConfig` (prompts,
tool selection, workflow settings). Only the deterministic evaluator
can promote a candidate, and the evaluator / held-out benchmark are
never touched by the optimizer.
"""

from .config import AgentConfig, WorkflowSettings, ToolConfig, diff_configs
from .tasks import Task, load_tasks, load_benchmark
from .backends import Backend, SimulatedBackend, LLMBackend
from .runner import run_task, run_suite
from .evaluator import execute_code, compute_metrics_for_tasks
from .failures import classify_failure, analyze_failures, group_patterns
from .optimizer import Candidate, generate_candidates
from .experiments import PromotionGate, evaluate_config
from .versions import VersionStore
from .controller import LoopConfig, run_loop

__all__ = [
    "AgentConfig", "WorkflowSettings", "ToolConfig", "diff_configs",
    "Task", "load_tasks", "load_benchmark",
    "Backend", "SimulatedBackend", "LLMBackend",
    "run_task", "run_suite", "execute_code", "compute_metrics_for_tasks",
    "classify_failure", "analyze_failures", "group_patterns",
    "Candidate", "generate_candidates",
    "PromotionGate", "evaluate_config", "VersionStore", "LoopConfig", "run_loop",
]

__version__ = "0.1.0"
