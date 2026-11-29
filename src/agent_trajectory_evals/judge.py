"""Calibrated LLM-as-a-judge.

Uncalibrated judges are expensive vibes. This module will measure a
judge's verbosity, position, and self-preference biases against a
human-labeled anchor set, then report a calibrated score.

The anchor set is intentionally sized at about 100–150 labels, with
sample size justified by the bootstrap / MDE helpers in eval-rigor —
not an arbitrary 500.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from agent_trajectory_evals.anchors import Anchor
from agent_trajectory_evals.types import Trajectory

BiasKind = Literal["verbosity", "position", "self_preference"]


@dataclass(frozen=True)
class BiasEstimate:
    """Measured bias of a judge along one axis."""

    kind: BiasKind
    effect: float
    ci_low: float | None = None
    ci_high: float | None = None
    n: int = 0
    notes: str = ""


@dataclass(frozen=True)
class JudgeScore:
    """A single judge rating, plus the raw completion for audit."""

    label: str
    score: float
    rationale: str | None = None
    raw: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class BiasReport:
    """Full calibration report against the anchor set."""

    agreement_with_anchors: float
    biases: tuple[BiasEstimate, ...]
    n_anchors: int
    judge_name: str


class CalibratedJudge:
    """LLM-as-a-judge with explicit bias measurement against human anchors.

    All public methods are typed stubs. The scaffold exists so the
    calibration protocol, anchor schema, and report shape can be reviewed
    before any model money is spent. See PROJECT_PLAN.md.
    """

    def __init__(
        self,
        model: str,
        *,
        rubric: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        self.model = model
        self.rubric = rubric
        self.temperature = temperature

    def score(
        self,
        artifact: Trajectory | str,
        *,
        rubric: str | None = None,
    ) -> JudgeScore:
        """Rate one trajectory or answer against the rubric."""
        raise NotImplementedError(
            "Judge scoring is a typed stub. Milestone: call a configured "
            "model (or a local open model) and return a structured JudgeScore."
        )

    def measure_biases(self, anchors: Sequence[Anchor]) -> BiasReport:
        """Measure verbosity, position, and self-preference vs. human anchors.

        Args:
            anchors: Human-labeled items, targeted at ~100–150 after a
                sample-size pass in eval-rigor (not 500 by default).
        """
        raise NotImplementedError(
            "Bias measurement is a typed stub. Milestone: run the three "
            "standard bias probes (verbosity, position, self-preference) "
            "against the anchor set and report effects with CIs."
        )

    def calibrate(self, anchors: Sequence[Anchor]) -> BiasReport:
        """Alias for `measure_biases`; reserved for fitted calibration maps."""
        return self.measure_biases(anchors)
