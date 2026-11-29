"""Smoke tests for the in-memory trajectory recorder."""

from __future__ import annotations

from agent_trajectory_evals.recorder import TrajectoryRecorder
from agent_trajectory_evals.types import ToolCall


def test_recorder_finalizes_a_trajectory() -> None:
    rec = TrajectoryRecorder(run_id="r1", task_id="t1")
    rec.record_llm("s1", prompt="hello", completion="world")
    rec.record_tool(
        "s2",
        ToolCall(name="retrieve", arguments={"query": "hello"}, output={"doc_ids": ["d1"]}),
    )
    rec.set_final("world", latency_ms=12.5)
    traj = rec.finalize(success=True)
    assert traj.run_id == "r1"
    assert traj.task_id == "t1"
    assert len(traj.steps) == 2
    assert traj.steps[0].kind == "llm"
    assert traj.tool_calls()[0].name == "retrieve"
    assert traj.final_output == "world"
    assert traj.latency_ms == 12.5
    assert traj.success is True
