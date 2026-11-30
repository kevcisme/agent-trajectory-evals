# agent-trajectory-evals

Step-level trajectory grading, counterfactual replay, and a calibrated LLM-as-a-judge for tool-using agents.

Final-answer evals hide the exact step where an agent breaks. This harness treats the **trajectory** as the unit of accountability: every LLM hop and tool call is recorded, scored against a deterministic DAG, and (later) replayed after a single-node swap.

This is the core layer of a three-repo AI-evals portfolio. It is designed to plug into [`eval-rigor`](../eval-rigor) (significance + CI gate) and to sit under the same `SystemUnderTest` protocol as [`rag-agent-redteam`](../rag-agent-redteam).

> Status: scaffold. The DAG grader, toy RAG/tool agent, and in-memory recorder are implemented and tested. Replay and the calibrated judge are typed stubs with a plan in [PROJECT_PLAN.md](PROJECT_PLAN.md).

## Why this exists

I was encountering pretty similar problems across builds for evals and I didn't see any repos that solved this in the more obvious way. When deploying stuff into an LLM or agentic system, you're mostly trying to figure out if the system is degrading or improving. This reminded me a lot of past instances in machine learning where we tried to measure model drift. 

- A deterministic DAG grader catches hallucinated API parameters and skipped safety checks without calling a model.
- A pluggable SUT protocol means the same grader can score a tiny fixture agent today and [Toduo](https://github.com/kevcisme) (LLM task extraction, embeddings, pgvector) later.
- A calibrated judge, sized at ~100–150 human anchors with a sample-size justification from `eval-rigor`, is the opposite of "expensive vibes."

## Architecture

```mermaid
flowchart LR
    Task --> SUT["System Under Test<br/>toy agent or Toduo adapter"]
    SUT --> Rec[Trajectory Recorder]
    Rec --> Traj[Trajectory]
    Traj --> Grader["DAG Trajectory Grader"]
    Traj --> Replay["Counterfactual Replay Debugger"]
    Traj --> Judge["Calibrated LLM-as-Judge"]
    Anchors["Human anchors<br/>~100–150"] --> Judge
    DAG["DAG Spec"] --> Grader
    Grader --> Schema["EvalRun JSON"]
    Judge --> Schema
    Schema --> Rigor["eval-rigor gate"]
```

## What's implemented now

| Module | State | Notes |
|---|---|---|
| `grade_trajectory` | **Working** | Fails on hallucinated params, skipped safety checks, illegal transitions, missing required nodes |
| `ToyRagAgent` | **Working** | Deterministic retrieve → citation check → answer. No API keys. |
| `TrajectoryRecorder` | **Working** | In-memory hop log |
| `ToduoAdapter` | Stub | Typed hook for github.com/kevcisme |
| `CounterfactualReplayDebugger` | Stub | Swap one node, replay the suffix |
| `CalibratedJudge` / `AnchorSet` | Stub | Verbosity, position, self-preference vs. anchors |

## Quickstart

Requires Python 3.11+. No API keys.

```bash
cd agent-trajectory-evals
uv sync --group dev
uv run pytest
```

Or without uv:

```bash
pip install -e ".[dev]"
pytest
```

Grade the toy agent, then deliberately break it:

```python
from agent_trajectory_evals import (
    ToyRagAgent,
    Task,
    grade_trajectory,
    retrieval_safety_dag,
)

spec = retrieval_safety_dag()

good = ToyRagAgent().run(Task("hours", "What time does the library close?"))
print(grade_trajectory(good, spec).passed)  # True

skipped = ToyRagAgent(skip_safety=True).run(Task("hours", "What time does the library close?"))
print([f.code for f in grade_trajectory(skipped, spec).failures])
# ['skipped_safety_check', 'missing_required_node']

hallucinated = ToyRagAgent(hallucinate_doc_id="doc-999").run(
    Task("hours", "What time does the library close?")
)
print([f.code for f in grade_trajectory(hallucinated, spec).failures])
# ['hallucinated_param']
```

`GradeResult.to_eval_case()` emits the shared schema that `eval-rigor`'s GitHub Action consumes.

## Repository layout

```
src/agent_trajectory_evals/
  types.py       Trajectory, Step, ToolCall, GradeResult
  dag.py         DAGSpec, ParamConstraint
  grader.py      grade_trajectory (working)
  toy_agent.py   deterministic SUT + the retrieve-safety-answer DAG
  sut.py         SystemUnderTest protocol, ToduoAdapter stub
  recorder.py    in-memory TrajectoryRecorder
  replay.py      CounterfactualReplayDebugger stub
  judge.py       CalibratedJudge stub
  anchors.py     Anchor / AnchorSet
tests/
```

## License

MIT © 2026 Kevin Coyle
