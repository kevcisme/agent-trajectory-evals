# Project plan: agent-trajectory-evals

## Goal and why it matters for hiring

Build a flagship eval harness that a senior AI engineer would actually use: one that scores **how** an agent got to an answer, not just the final string.

Most public "agent eval" demos score the last message. That hides the failure mode that matters in production — a hallucinated tool argument, a skipped safety check, a bad retrieval hop ten steps earlier. This repo makes the trajectory the unit of accountability, then adds the two tools you need once you can see the hops: a counterfactual replay debugger, and a judge you have actually calibrated.

The hiring story is specific. Kevin Coyle is Director, AI & Analytics and a Member of the Technical Staff at Alvarez & Marsal, and teaches Software Engineering for AI and Deploying AI at Scale at Caltech. The work this harness measures is the work he already does: production retrieval, agents, and evaluation. A public, tight implementation of trajectory grading plus a methodology write-up is much stronger portfolio evidence than another consumer app.

## Scope

**In scope**

- A pluggable `SystemUnderTest` protocol, a deterministic toy RAG/tool agent, and a Toduo adapter hook (https://github.com/kevcisme).
- A step-level grader that scores tool calls against a deterministic DAG, failing a run on hallucinated API parameters or skipped safety checks.
- A counterfactual replay debugger: record every LLM hop and tool output, swap one node, replay the rest.
- A calibrated LLM-as-a-judge that measures verbosity, position, and self-preference bias against a human-labeled anchor set of **~100–150** items, with the size justified by `eval-rigor`'s sample-size / MDE helpers. Not 500 by default.
- Export of per-case results in the `eval-rigor` EvalRun schema so the CI gate can consume this suite.

**Out of scope (non-goals)**

- A general agent framework or a new orchestration runtime. We measure systems; we do not replace LangGraph, Autogen, or MCP hosts.
- Fine-tuning, DPO flywheels, or serving infrastructure.
- Shadow-routing production traffic, or any path that needs live user data.
- A 500-label anchor set as a starting requirement. If MDE math later says we need more labels for a particular claim, we collect more; we do not pretend 500 is magic.
- Secrets, paid-API-only reproduction, or any eval that cannot run a useful subset offline.

## Architecture

```
Task
  └─ SystemUnderTest.run()        toy agent | Toduo adapter | future SUTs
        └─ TrajectoryRecorder     every LLM hop + tool output
              └─ Trajectory
                    ├─ grade_trajectory(traj, DAGSpec)   deterministic
                    ├─ CounterfactualReplayDebugger      swap one node, replay
                    └─ CalibratedJudge                   bias-measured vs anchors
                          └─ GradeResult / JudgeScore
                                └─ EvalRun JSON ──► eval-rigor regression gate
```

The DAG is data, not code: nodes name tools or safety checks, edges are legal transitions, and `ParamConstraint` captures required args, allowed enums, and "this ID must have appeared in a prior tool output."

## Milestones

### Phase 1 — Grader and toy SUT (weeks 1–2)

**Deliverables**

- Frozen types for `Trajectory`, `Step`, `ToolCall`, `DAGSpec`, `GradeResult`.
- Fully tested `grade_trajectory` covering: happy path, skipped safety, hallucinated params (enum + prior-output refs), unexpected tools, missing required nodes, empty trajectories.
- `ToyRagAgent` as a no-key SUT with knobs to skip safety or hallucinate a doc id.
- README quickstart and schema export (`to_eval_case`).

**Acceptance criteria**

- `pytest` is green with no network and no secrets.
- A reader can grade a passing and a failing toy trajectory in under ten lines of Python.
- Failure codes are stable strings (`skipped_safety_check`, `hallucinated_param`, …) suitable for later aggregation.

*This phase is what the scaffold already ships.*

### Phase 2 — Real-ish SUT and Toduo spike (weeks 3–4)

**Deliverables**

- A slightly less toy retriever (BM25 or a local MiniLM index over a fixed fixture corpus).
- `ToduoAdapter` spike: run Toduo (or a recorded Toduo session) through `SystemUnderTest` and produce a real trajectory.
- DAG specs for 5–10 Toduo-like tasks (extract / retrieve / write).
- First EvalRun JSON checked in under `examples/`.

**Acceptance criteria**

- At least one non-toy SUT path is documented and runnable with a local model *or* a recorded fixture (no required API key).
- Adapter failures are explicit (timeouts, schema misses), not silent.

### Phase 3 — Counterfactual replay debugger (weeks 5–6)

**Deliverables**

- Persistent recordings (JSON) of every hop.
- `swap` of exactly one LLM hop or tool output.
- `replay` of the suffix through the same SUT, with the prefix frozen.
- A CLI or notebook that shows "original vs. swapped" side by side, including grader deltas.

**Acceptance criteria**

- Swapping a bad tool argument for a good one (or the reverse) changes the grader outcome in a fixture case.
- Replays are deterministic given a deterministic SUT and a temperature-0 stub.
- Prefix immutability is tested: hops before the swap are byte-identical.

### Phase 4 — Calibrated judge and anchors (weeks 7–8)

**Deliverables**

- Anchor schema + 100–150 human labels on a documented rubric (pass/fail or a short ordinal scale), with a sample-size write-up using `eval-rigor.required_sample_size`.
- Bias probes: verbosity (long vs. short answers), position (order of candidates), self-preference (judge model grading its own completions vs. another model's).
- `BiasReport` with effects and confidence intervals (delegate the CI math to `eval-rigor.paired_bootstrap`).
- First methodology blog post (see below).

**Acceptance criteria**

- A third party can re-run calibration against the published anchors and reproduce the bias table within resampling noise.
- The write-up states what the judge is *not* calibrated for.
- No claim of "500 anchors" is made. The actual n and the MDE it supports are reported.

### Stretch

- Partial-credit scoring (per-node, not just all-or-nothing).
- MCP tool-schema library so DAGs can be authored from a tool manifest.
- OpenTelemetry export of trajectories.

## Datasets and models

**Cheap / open (default path)**

- Fixture corpora checked into the repo (the toy library docs, plus a larger public-domain or permissively licensed set).
- Retrievers: BM25 (`rank-bm25`) and/or `sentence-transformers` MiniLM, run locally.
- Local judges / SUTs: Qwen2.5-0.5B / 1.5B, Llama-3.2-1B, or another GGUF that runs on a laptop. Optional: TinyLlama for smoke tests.
- Public traces if needed for replay fixtures: synthetic traces we generate ourselves, not scraped user logs.

**API options (optional, never required to run tests)**

- OpenAI or Azure OpenAI (matches the A&M stack) for the judge and for a stronger SUT.
- Anthropic as a second judge, useful for the self-preference probe.

Keys stay in the environment, never in the repo. CI uses only the deterministic grader and fixtures.

## Evaluation metrics

- **DAG pass rate**: share of trajectories with zero grader failures.
- **Failure mix**: counts by `Failure.code` (the interesting chart).
- **Step-level precision** (phase 3+): of the nodes the agent ran, how many were legal and well-typed.
- **Judge agreement**: exact or adjacent agreement with human anchors.
- **Bias effects**: verbosity / position / self-preference deltas with bootstrap CIs from `eval-rigor`.
- **Latency** (p50 / p95) on each case, so the CI gate can catch spikes.

## Risks

- **Over-fitting the DAG to the toy agent.** Mitigation: write the DAG language first, then a second SUT (Toduo or a second fixture) before calling the grader "done."
- **Judge calibration theater.** A bias table on 20 labels is not a calibration. Mitigation: size the set with MDE math and refuse to publish a number the n cannot support.
- **Toduo coupling.** Toduo is a private-ish side project; the adapter must degrade to recorded fixtures so the harness stays reproducible if Toduo is down or closed.
- **Scope creep into an agent framework.** Mitigation: the SUT protocol stays small (`run(task) -> Trajectory`).
- **Leaking internal A&M systems.** Mitigation: no client data, no internal prompts. Public write-ups use the toy agent, Toduo, or synthetic tasks.

## Blog-post / write-up plan (methodology teardown)

Three posts, not one giant dump. These are the "public eval methodology teardown" item from the original idea list.

1. **"The trajectory is the unit of accountability"** — why final-answer evals lie, the DAG grader, and three failure codes in the wild (skipped safety, hallucinated params, illegal transitions). Ship with Phase 1–2.
2. **"Swap one node"** — a replay debugger case study: a 14-step (or at least multi-step) failure that only makes sense once you replace a single hop. Ship with Phase 3.
3. **"Calibrated judges, not expensive vibes"** — the 100–150 anchor protocol, the three bias probes, and the sample-size math. Ship with Phase 4. Link the CIs to `eval-rigor`.

All three should include the rubric, the prompts, and the statistical framing — not just screenshots of a dashboard.

## How this repo connects to the other two

- **eval-rigor** consumes this repo's `GradeResult.to_eval_case()` / EvalRun JSON. The GitHub Action in `eval-rigor` is the CI regression gate for this suite: fail the PR if DAG pass rate drops more than 2 points *and* the drop is significant, or if p95 latency spikes. This repo also *uses* `eval-rigor`'s sample-size helpers to justify the anchor-set size.
- **rag-agent-redteam** can emit trajectories through the same `SystemUnderTest` protocol (or at least the same EvalRun schema). Adversarial RAG packs and fuzz cases become additional suites that this grader, or the red-team's own metrics, score, and that `eval-rigor` then gates. The robustness layer answers "does it abstain / resist injection?"; this repo answers "did it follow the tool protocol?"
