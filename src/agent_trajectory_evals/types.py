"""Shared types for trajectories, tool calls, and eval results.

These types are the interchange format consumed by eval-rigor and, later,
by rag-agent-redteam suites that want to grade a tool-using agent.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

StepKind = Literal["llm", "tool", "safety"]


@dataclass(frozen=True)
class ToolCall:
    """A single tool / API invocation recorded in a trajectory."""

    name: str
    arguments: Mapping[str, Any]
    output: Any | None = None


@dataclass(frozen=True)
class Step:
    """One hop in an agent trajectory: an LLM call, a tool call, or a safety check."""

    step_id: str
    kind: StepKind
    tool_call: ToolCall | None = None
    prompt: str | None = None
    completion: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Trajectory:
    """An ordered record of every LLM hop and tool output for one task run."""

    run_id: str
    task_id: str
    steps: tuple[Step, ...]
    final_output: Any | None = None
    success: bool | None = None
    latency_ms: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def tool_calls(self) -> tuple[ToolCall, ...]:
        """Return tool calls in execution order, including safety tools."""
        return tuple(step.tool_call for step in self.steps if step.tool_call is not None)


@dataclass(frozen=True)
class Failure:
    """A deterministic grader finding at a specific step."""

    code: Literal[
        "skipped_safety_check",
        "hallucinated_param",
        "missing_required_param",
        "unexpected_tool",
        "illegal_transition",
        "missing_required_node",
        "empty_trajectory",
    ]
    message: str
    step_id: str | None = None
    node_id: str | None = None


@dataclass(frozen=True)
class GradeResult:
    """Outcome of grading one trajectory against a DAG spec."""

    passed: bool
    score: float
    failures: tuple[Failure, ...]
    matched_nodes: tuple[str, ...]
    task_id: str | None = None
    run_id: str | None = None

    def to_eval_case(self) -> dict[str, Any]:
        """Serialize to the eval-rigor case schema."""
        return {
            "id": self.task_id or self.run_id,
            "success": 1 if self.passed else 0,
            "score": self.score,
            "failures": [f.code for f in self.failures],
        }
