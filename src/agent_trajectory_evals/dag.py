"""Deterministic DAG specification that a trajectory must satisfy.

The DAG is the unit of accountability: each node is an expected tool call
or safety check, edges are legal transitions, and parameter constraints
catch hallucinated API arguments.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class ParamConstraint:
    """Constraints on the arguments of a tool call.

    Attributes:
        required: Argument names that must be present.
        allowed_values: If set for a name, the argument must be one of these values.
        from_prior_output_keys: Argument names whose values must have appeared
            in a prior tool output (catches hallucinated IDs, doc refs, etc.).
    """

    required: frozenset[str] = field(default_factory=frozenset)
    allowed_values: Mapping[str, frozenset[Any]] = field(default_factory=dict)
    from_prior_output_keys: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class DAGNode:
    """One expected step in the agent workflow."""

    node_id: str
    kind: Literal["tool", "safety", "llm"] = "tool"
    tool_name: str | None = None
    required: bool = True
    param_constraints: ParamConstraint | None = None
    next_nodes: tuple[str, ...] = ()


@dataclass(frozen=True)
class DAGSpec:
    """A deterministic expected-path spec for a task or task family.

    `safety_before` maps a tool name to safety node IDs that must already
    have been executed before that tool may run. Skipping any of them is
    a `skipped_safety_check` failure, even if the DAG walk would otherwise
    allow a shortcut.
    """

    name: str
    start: str
    nodes: Mapping[str, DAGNode]
    safety_before: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def get(self, node_id: str) -> DAGNode:
        try:
            return self.nodes[node_id]
        except KeyError as exc:
            raise KeyError(f"DAG {self.name!r} has no node {node_id!r}") from exc
