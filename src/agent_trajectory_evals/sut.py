"""System-under-test protocol and adapters.

The harness is built around a narrow `SystemUnderTest` protocol so a toy
RAG/tool agent, a local fixture, or a real app (Toduo) can be swapped in
without changing the grader, recorder, or judge.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from agent_trajectory_evals.types import Trajectory


class Task:
    """A single eval case presented to a system under test."""

    def __init__(
        self,
        task_id: str,
        prompt: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.task_id = task_id
        self.prompt = prompt
        self.metadata = metadata or {}


@runtime_checkable
class SystemUnderTest(Protocol):
    """Pluggable agent or application that can run a task and emit a trajectory."""

    name: str

    def run(self, task: Task) -> Trajectory:
        """Execute the task and return a recorded trajectory."""
        ...


class ToduoAdapter:
    """Adapter stub for wiring in Toduo (https://github.com/kevcisme).

    Toduo is an LLM task-extraction app (embeddings + pgvector). Once the
    adapter is implemented, Toduo becomes a first-class system under test:
    each user request is a `Task`, and every LLM hop plus retrieval/tool
    call is recorded as a `Trajectory` for the DAG grader and replay debugger.

    This class is a typed placeholder. Implementation lands in a later
    milestone; see PROJECT_PLAN.md.
    """

    name = "toduo"

    def __init__(self, endpoint: str | None = None, **kwargs: Any) -> None:
        self.endpoint = endpoint
        self.kwargs = kwargs

    def run(self, task: Task) -> Trajectory:
        raise NotImplementedError(
            "ToduoAdapter is a typed hook for a later milestone. "
            "Point it at a Toduo checkout (github.com/kevcisme) and record "
            "each LLM hop and retrieval call into a Trajectory."
        )
