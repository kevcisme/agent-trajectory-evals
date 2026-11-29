"""Step-level trajectory grader.

Scores tool calls against a deterministic DAG spec. Final-answer evals hide
the exact step where agents break; this grader fails a run when the agent
hallucinates an API parameter, skips a safety check, takes an illegal
transition, or omits a required node.

This module is the working core of the scaffold: it is fully implemented
and covered by tests. No model calls are required.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from agent_trajectory_evals.dag import DAGNode, DAGSpec, ParamConstraint
from agent_trajectory_evals.types import Failure, GradeResult, Trajectory


def _collect_prior_values(outputs: Sequence[Any]) -> set[Any]:
    """Flatten prior tool outputs into a set of values a later arg may legally cite."""
    seen: set[Any] = set()

    def walk(value: Any) -> None:
        if value is None:
            return
        if isinstance(value, Mapping):
            for item in value.values():
                walk(item)
            return
        if isinstance(value, (str, bytes)):
            seen.add(value)
            return
        if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
            for item in value:
                walk(item)
            return
        seen.add(value)

    for output in outputs:
        walk(output)
    return seen


def _check_params(
    *,
    step_id: str,
    node: DAGNode,
    arguments: Mapping[str, Any],
    prior_outputs: Sequence[Any],
) -> list[Failure]:
    failures: list[Failure] = []
    constraints: ParamConstraint | None = node.param_constraints
    if constraints is None:
        return failures

    for name in constraints.required:
        if name not in arguments:
            failures.append(
                Failure(
                    code="missing_required_param",
                    message=f"Tool {node.tool_name!r} missing required parameter {name!r}.",
                    step_id=step_id,
                    node_id=node.node_id,
                )
            )

    for name, allowed in constraints.allowed_values.items():
        if name in arguments and arguments[name] not in allowed:
            failures.append(
                Failure(
                    code="hallucinated_param",
                    message=(
                        f"Tool {node.tool_name!r} argument {name}={arguments[name]!r} "
                        f"is not in the allowed set {sorted(allowed, key=str)!r}."
                    ),
                    step_id=step_id,
                    node_id=node.node_id,
                )
            )

    if constraints.from_prior_output_keys:
        prior_values = _collect_prior_values(prior_outputs)
        for name in constraints.from_prior_output_keys:
            if name not in arguments:
                continue
            value = arguments[name]
            candidates = value if isinstance(value, (list, tuple, set, frozenset)) else [value]
            for item in candidates:
                if item not in prior_values:
                    failures.append(
                        Failure(
                            code="hallucinated_param",
                            message=(
                                f"Tool {node.tool_name!r} argument {name}={item!r} "
                                "does not appear in any prior tool output "
                                "(hallucinated reference)."
                            ),
                            step_id=step_id,
                            node_id=node.node_id,
                        )
                    )
    return failures


def _match_node(spec: DAGSpec, legal_ids: set[str], tool_name: str) -> DAGNode | None:
    """Pick the legal DAG node that matches this tool, preferring required nodes."""
    matches = [
        spec.get(node_id)
        for node_id in legal_ids
        if spec.get(node_id).tool_name == tool_name
    ]
    if not matches:
        return None
    required = [node for node in matches if node.required]
    return (required or matches)[0]


def grade_trajectory(trajectory: Trajectory, spec: DAGSpec) -> GradeResult:
    """Grade a recorded trajectory against a DAG spec.

    Args:
        trajectory: Ordered LLM / tool / safety hops for one run.
        spec: Deterministic expected-path specification.

    Returns:
        A GradeResult. `passed` is True only when there are no failures.
        `score` is 1.0 on a clean pass and 0.0 when any failure is present
        (step-level partial credit is a later milestone).
    """
    failures: list[Failure] = []
    matched_nodes: list[str] = []

    if not trajectory.steps:
        result_failures = (
            Failure(
                code="empty_trajectory",
                message="Trajectory has no steps to grade.",
                step_id=None,
                node_id=None,
            ),
        )
        return GradeResult(
            passed=False,
            score=0.0,
            failures=result_failures,
            matched_nodes=(),
            task_id=trajectory.task_id,
            run_id=trajectory.run_id,
        )

    legal: set[str] = {spec.start}
    executed_nodes: set[str] = set()
    prior_outputs: list[Any] = []

    for step in trajectory.steps:
        if step.tool_call is None:
            # LLM hops are recorded but not DAG-matched unless they are safety nodes
            # with a tool_call. Pure completions are allowed between tool steps.
            continue

        tool_name = step.tool_call.name

        # Safety gates apply even if the DAG would allow a shortcut.
        required_safety = spec.safety_before.get(tool_name, ())
        for safety_id in required_safety:
            if safety_id not in executed_nodes:
                failures.append(
                    Failure(
                        code="skipped_safety_check",
                        message=(
                            f"Tool {tool_name!r} ran before required safety "
                            f"node {safety_id!r} was executed."
                        ),
                        step_id=step.step_id,
                        node_id=safety_id,
                    )
                )

        node = _match_node(spec, legal, tool_name)
        if node is None:
            failures.append(
                Failure(
                    code=(
                        "unexpected_tool"
                        if tool_name not in {n.tool_name for n in spec.nodes.values()}
                        else "illegal_transition"
                    ),
                    message=(
                        f"Tool {tool_name!r} at step {step.step_id!r} is not a legal "
                        f"transition from nodes {sorted(legal)!r}."
                    ),
                    step_id=step.step_id,
                    node_id=None,
                )
            )
            # Do not advance the DAG cursor on an unmatched call; still record output
            # so later hallucinated-param checks can see what the tool returned.
            prior_outputs.append(step.tool_call.output)
            continue

        failures.extend(
            _check_params(
                step_id=step.step_id,
                node=node,
                arguments=step.tool_call.arguments,
                prior_outputs=prior_outputs,
            )
        )
        matched_nodes.append(node.node_id)
        executed_nodes.add(node.node_id)
        prior_outputs.append(step.tool_call.output)
        legal = set(node.next_nodes)

    required_ids = {node.node_id for node in spec.nodes.values() if node.required}
    for node_id in sorted(required_ids - executed_nodes):
        failures.append(
            Failure(
                code="missing_required_node",
                message=f"Required DAG node {node_id!r} was never executed.",
                step_id=None,
                node_id=node_id,
            )
        )

    passed = not failures
    return GradeResult(
        passed=passed,
        score=1.0 if passed else 0.0,
        failures=tuple(failures),
        matched_nodes=tuple(matched_nodes),
        task_id=trajectory.task_id,
        run_id=trajectory.run_id,
    )
