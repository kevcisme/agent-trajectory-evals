"""Trajectory recorder: capture every LLM hop and tool output."""

from __future__ import annotations

from typing import Any

from agent_trajectory_evals.types import Step, ToolCall, Trajectory


class TrajectoryRecorder:
    """In-memory recorder that assembles a `Trajectory` hop by hop.

    Persistence, serialization to disk, and OpenTelemetry export are
    later milestones. The in-memory API is sketched here so the replay
    debugger and SUT protocol have a stable surface to target.
    """

    def __init__(self, run_id: str, task_id: str) -> None:
        self.run_id = run_id
        self.task_id = task_id
        self._steps: list[Step] = []
        self._final_output: Any = None
        self._latency_ms: float | None = None

    def record_llm(self, step_id: str, prompt: str, completion: str, **metadata: Any) -> Step:
        """Record a single LLM hop."""
        step = Step(
            step_id=step_id,
            kind="llm",
            prompt=prompt,
            completion=completion,
            metadata=metadata,
        )
        self._steps.append(step)
        return step

    def record_tool(
        self, step_id: str, call: ToolCall, *, safety: bool = False, **metadata: Any
    ) -> Step:
        """Record a tool call and its output."""
        step = Step(
            step_id=step_id,
            kind="safety" if safety else "tool",
            tool_call=call,
            metadata=metadata,
        )
        self._steps.append(step)
        return step

    def set_final(self, output: Any, *, latency_ms: float | None = None) -> None:
        self._final_output = output
        self._latency_ms = latency_ms

    def finalize(self, *, success: bool | None = None) -> Trajectory:
        """Freeze the recorded hops into an immutable Trajectory."""
        return Trajectory(
            run_id=self.run_id,
            task_id=self.task_id,
            steps=tuple(self._steps),
            final_output=self._final_output,
            success=success,
            latency_ms=self._latency_ms,
        )
