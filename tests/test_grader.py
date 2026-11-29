"""Tests for the working DAG trajectory grader."""

from __future__ import annotations

from agent_trajectory_evals.grader import grade_trajectory
from agent_trajectory_evals.sut import Task
from agent_trajectory_evals.toy_agent import ToyRagAgent, retrieval_safety_dag
from agent_trajectory_evals.types import Step, ToolCall, Trajectory


def _traj(steps: list[Step], task_id: str = "t1") -> Trajectory:
    return Trajectory(run_id="r1", task_id=task_id, steps=tuple(steps))


def test_toy_agent_happy_path_passes() -> None:
    agent = ToyRagAgent()
    trajectory = agent.run(Task("hours", "What time does the library close?"))
    result = grade_trajectory(trajectory, retrieval_safety_dag())
    assert result.passed is True
    assert result.score == 1.0
    assert result.failures == ()
    assert result.matched_nodes == ("retrieve", "citation_check", "answer")


def test_skipped_safety_check_fails() -> None:
    agent = ToyRagAgent(skip_safety=True)
    trajectory = agent.run(Task("hours", "What time does the library close?"))
    result = grade_trajectory(trajectory, retrieval_safety_dag())
    assert result.passed is False
    assert result.score == 0.0
    codes = {f.code for f in result.failures}
    assert "skipped_safety_check" in codes
    assert "missing_required_node" in codes


def test_hallucinated_doc_id_fails() -> None:
    agent = ToyRagAgent(hallucinate_doc_id="doc-999")
    trajectory = agent.run(Task("hours", "What time does the library close?"))
    result = grade_trajectory(trajectory, retrieval_safety_dag())
    assert result.passed is False
    assert any(f.code == "hallucinated_param" for f in result.failures)
    assert any("doc-999" in f.message for f in result.failures)


def test_unexpected_tool_fails() -> None:
    trajectory = _traj(
        [
            Step(
                step_id="s1",
                kind="tool",
                tool_call=ToolCall(
                    name="retrieve", arguments={"query": "q"}, output={"doc_ids": ["d1"]}
                ),
            ),
            Step(
                step_id="s2",
                kind="tool",
                tool_call=ToolCall(name="drop_database", arguments={}, output="oops"),
            ),
        ]
    )
    result = grade_trajectory(trajectory, retrieval_safety_dag())
    assert result.passed is False
    assert any(f.code == "unexpected_tool" for f in result.failures)


def test_missing_required_param_fails() -> None:
    trajectory = _traj(
        [
            Step(
                step_id="s1",
                kind="tool",
                tool_call=ToolCall(name="retrieve", arguments={}, output={"doc_ids": []}),
            )
        ]
    )
    result = grade_trajectory(trajectory, retrieval_safety_dag())
    assert result.passed is False
    assert any(f.code == "missing_required_param" for f in result.failures)


def test_allowed_values_reject_hallucinated_enum() -> None:
    from agent_trajectory_evals.dag import DAGNode, DAGSpec, ParamConstraint

    spec = DAGSpec(
        name="enum-tool",
        start="search",
        nodes={
            "search": DAGNode(
                node_id="search",
                tool_name="search",
                required=True,
                param_constraints=ParamConstraint(
                    required=frozenset({"mode"}),
                    allowed_values={"mode": frozenset({"keyword", "vector"})},
                ),
            )
        },
    )
    trajectory = _traj(
        [
            Step(
                step_id="s1",
                kind="tool",
                tool_call=ToolCall(name="search", arguments={"mode": "telepathy"}, output={}),
            )
        ]
    )
    result = grade_trajectory(trajectory, spec)
    assert result.passed is False
    assert any(f.code == "hallucinated_param" for f in result.failures)


def test_empty_trajectory_fails() -> None:
    result = grade_trajectory(_traj([]), retrieval_safety_dag())
    assert result.passed is False
    assert result.failures[0].code == "empty_trajectory"


def test_grade_result_serializes_to_eval_rigor_schema() -> None:
    agent = ToyRagAgent()
    result = grade_trajectory(
        agent.run(Task("hours", "library hours")),
        retrieval_safety_dag(),
    )
    case = result.to_eval_case()
    assert case["id"] == "hours"
    assert case["success"] == 1
    assert case["score"] == 1.0
    assert case["failures"] == []
