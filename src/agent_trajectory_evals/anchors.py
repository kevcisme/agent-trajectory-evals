"""Human-labeled anchor set for judge calibration.

Target size is ~100–150 anchors, justified with eval-rigor's sample-size
and minimum-detectable-effect helpers. A 500-label set is not required
for a defensible first calibration and is called out as optional stretch.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal


@dataclass(frozen=True)
class Anchor:
    """One human-labeled artifact used to calibrate a judge."""

    anchor_id: str
    input_text: str
    human_label: str
    human_score: float | None = None
    rationale: str | None = None
    split: Literal["train", "dev", "probe"] = "dev"
    metadata: Mapping[str, Any] = field(default_factory=dict)


class AnchorSet:
    """A versioned collection of human labels.

    Load/save and inter-annotator agreement are later milestones. The
    constructor and in-memory iteration are provided so tests and the
    judge API have a stable type to program against.
    """

    def __init__(self, anchors: Sequence[Anchor], *, name: str = "default") -> None:
        self.name = name
        self._anchors = tuple(anchors)

    def __len__(self) -> int:
        return len(self._anchors)

    def __iter__(self):
        return iter(self._anchors)

    def ids(self) -> tuple[str, ...]:
        return tuple(anchor.anchor_id for anchor in self._anchors)

    @classmethod
    def from_jsonl(cls, path: Path, *, name: str | None = None) -> AnchorSet:
        """Load anchors from JSONL. Not implemented in this scaffold."""
        raise NotImplementedError(
            "AnchorSet.from_jsonl is a typed stub. Milestone: load a "
            "versioned JSONL of ~100–150 human labels."
        )

    def to_jsonl(self, path: Path) -> None:
        """Persist anchors as JSONL. Not implemented in this scaffold."""
        raise NotImplementedError("AnchorSet.to_jsonl is a typed stub.")
