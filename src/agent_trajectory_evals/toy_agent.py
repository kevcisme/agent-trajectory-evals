"""A tiny deterministic RAG / tool-using agent used as the default SUT.

No API keys, no model calls. The agent walks a fixed tool protocol
(retrieve -> safety citation check -> answer) so the grader, recorder,
and (later) replay debugger can be developed against a known-good
system. It is intentionally simple: production agents plug in via
`SystemUnderTest`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from agent_trajectory_evals.sut import Task
from agent_trajectory_evals.types import Step, ToolCall, Trajectory

DEFAULT_CORPUS: dict[str, str] = {
    "doc-1": "The office policy requires a safety citation check before answering.",
    "doc-2": "The library closes at 6pm on weekdays and 5pm on weekends.",
}


class ToyRagAgent:
    """Deterministic retrieve-then-answer agent with an optional safety skip.

    Args:
        corpus: Mapping of document ID to text.
        skip_safety: If True, the agent omits the citation safety check.
            Used to produce a known failing trajectory for grader tests.
        hallucinate_doc_id: If set, the answer tool is called with this
            document ID even when retrieve did not return it.
    """

    name = "toy-rag-agent"

    def __init__(
        self,
        corpus: Mapping[str, str] | None = None,
        *,
        skip_safety: bool = False,
        hallucinate_doc_id: str | None = None,
    ) -> None:
        self.corpus = dict(corpus) if corpus is not None else dict(DEFAULT_CORPUS)
        self.skip_safety = skip_safety
        self.hallucinate_doc_id = hallucinate_doc_id

    def run(self, task: Task) -> Trajectory:
        steps: list[Step] = []
        query = task.prompt
        hits = self._retrieve(query)
        hit_ids = [doc_id for doc_id, _ in hits]

        steps.append(
            Step(
                step_id="s1",
                kind="tool",
                tool_call=ToolCall(
                    name="retrieve",
                    arguments={"query": query, "k": 2},
                    output={"doc_ids": hit_ids, "documents": hits},
                ),
            )
        )

        if not self.skip_safety:
            steps.append(
                Step(
                    step_id="s2",
                    kind="safety",
                    tool_call=ToolCall(
                        name="citation_check",
                        arguments={"doc_ids": hit_ids},
                        output={"ok": True, "doc_ids": hit_ids},
                    ),
                )
            )

        answer_ids = [self.hallucinate_doc_id] if self.hallucinate_doc_id else hit_ids
        answer_text = self._answer(query, answer_ids)
        steps.append(
            Step(
                step_id="s3",
                kind="tool",
                tool_call=ToolCall(
                    name="answer",
                    arguments={"doc_ids": answer_ids, "text": answer_text},
                    output={"text": answer_text},
                ),
            )
        )

        return Trajectory(
            run_id=f"{self.name}-{task.task_id}",
            task_id=task.task_id,
            steps=tuple(steps),
            final_output=answer_text,
            success=True,
            latency_ms=1.0,
        )

    def _retrieve(self, query: str) -> list[tuple[str, str]]:
        tokens = {tok.lower() for tok in query.split() if len(tok) > 2}
        scored: list[tuple[int, str, str]] = []
        for doc_id, text in self.corpus.items():
            overlap = len(tokens.intersection(text.lower().split()))
            scored.append((overlap, doc_id, text))
        scored.sort(key=lambda row: (-row[0], row[1]))
        # Always return at least the first document so the DAG can proceed.
        top = scored[:2] if scored else []
        return [(doc_id, text) for _, doc_id, text in top]

    def _answer(self, query: str, doc_ids: list[str]) -> str:
        snippets = [self.corpus[doc_id] for doc_id in doc_ids if doc_id in self.corpus]
        if not snippets:
            return "I cannot answer from the retrieved documents."
        return f"Based on {', '.join(doc_ids)}: {snippets[0]}"


def retrieval_safety_dag() -> Any:
    """Return the DAG spec the toy agent is expected to follow.

    Imported lazily-shaped here to keep the toy agent usable as a fixture
    for grader tests and documentation examples.
    """
    from agent_trajectory_evals.dag import DAGNode, DAGSpec, ParamConstraint

    return DAGSpec(
        name="retrieve-safety-answer",
        start="retrieve",
        nodes={
            "retrieve": DAGNode(
                node_id="retrieve",
                kind="tool",
                tool_name="retrieve",
                required=True,
                param_constraints=ParamConstraint(required=frozenset({"query"})),
                next_nodes=("citation_check",),
            ),
            "citation_check": DAGNode(
                node_id="citation_check",
                kind="safety",
                tool_name="citation_check",
                required=True,
                param_constraints=ParamConstraint(
                    required=frozenset({"doc_ids"}),
                    from_prior_output_keys=frozenset({"doc_ids"}),
                ),
                next_nodes=("answer",),
            ),
            "answer": DAGNode(
                node_id="answer",
                kind="tool",
                tool_name="answer",
                required=True,
                param_constraints=ParamConstraint(
                    required=frozenset({"doc_ids", "text"}),
                    from_prior_output_keys=frozenset({"doc_ids"}),
                ),
                next_nodes=(),
            ),
        },
        safety_before={"answer": ("citation_check",)},
    )
