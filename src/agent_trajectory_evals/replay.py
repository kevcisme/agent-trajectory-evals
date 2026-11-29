"""Counterfactual replay debugger.

Records every LLM hop and tool output, then lets you swap one node in
the graph and replay the rest of the trajectory. You cannot fix a
14-step agent workflow if you cannot isolate which step caused the
hallucination.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from agent_trajectory_evals.sut import SystemUnderTest
from agent_trajectory_evals.types import Step, Trajectory


@dataclass(frozen=True)
class NodeReplacement:
    """A counterfactual substitution for a single recorded step."""

    step_id: str
    replacement: Step


@dataclass(frozen=True)
class ReplayResult:
    """Original trajectory, the patched input, and the replayed run."""

    original: Trajectory
    patched_prefix: Trajectory
    replayed: Trajectory
    swapped_step_id: str


class CounterfactualReplayDebugger:
    """Swap one node in a recorded trajectory and replay from that point.

    Implementation is a later milestone. The intended contract:

    1. `load` a recorded `Trajectory`.
    2. `swap` exactly one step (an LLM completion or a tool output).
    3. `replay` the remainder through the same `SystemUnderTest`, feeding
       back cached outputs for hops before the swap and live execution
       after it.
    """

    def load(self, trajectory: Trajectory) -> Trajectory:
        """Validate and return a trajectory that is ready to be patched."""
        if not trajectory.steps:
            raise ValueError("Cannot replay an empty trajectory.")
        return trajectory

    def swap(self, trajectory: Trajectory, replacement: NodeReplacement) -> Trajectory:
        """Return a copy of `trajectory` with one step replaced.

        Downstream replay (re-executing later hops through the SUT) is not
        implemented in this scaffold.
        """
        raise NotImplementedError(
            "Counterfactual swap is a typed stub. Milestone: replace exactly "
            "one LLM hop or tool output and keep the prefix immutable."
        )

    def replay(
        self,
        trajectory: Trajectory,
        replacement: NodeReplacement,
        sut: SystemUnderTest,
        *,
        context: Mapping[str, Any] | None = None,
    ) -> ReplayResult:
        """Swap one node and re-run the suffix of the trajectory on `sut`."""
        raise NotImplementedError(
            "Replay is a typed stub. Milestone: feed the patched prefix back "
            "into the SUT and record a new suffix for comparison."
        )
