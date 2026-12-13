"""What a proposer is allowed to see, and what it must return.

This file is guarded by the integrity check, so the shape of the feedback cannot
be widened without changing ``MANIFEST``. A proposer sees the field names and,
for each past candidate, its discovery t statistic and whether it passed the
discovery gate. Nothing from validation, deduplication or the holdout year is
passed back: those stages act as gates the proposer never observes, so the
search cannot steer itself toward whatever happened to pass them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from .expr import Expr


@dataclass(frozen=True)
class Feedback:
    expr: str
    discovery_t: float
    passed_discovery: bool


@dataclass(frozen=True)
class ProposalContext:
    round: int
    fields: tuple[str, ...]
    history: tuple[Feedback, ...]


class Proposer(Protocol):
    def propose(self, ctx: ProposalContext, k: int) -> Sequence[Expr | str]:
        """Return candidate expressions. The harness only uses their text."""
        ...
