"""Proposers suggest candidate factors. They never touch data or the evaluator.

A proposer only sees a :class:`ProposalContext` (defined in ``interface.py``):
the field names and, for past candidates, their discovery t statistic and
whether they passed the discovery gate. Validation, deduplication and holdout
results are never passed back. The harness parses each proposal again from its
text, so this file is outside the integrity check by design.
"""

from __future__ import annotations

import re
from typing import Callable

import numpy as np

from .expr import Expr, parse
from .interface import Feedback, ProposalContext, Proposer

__all__ = ["Feedback", "ProposalContext", "Proposer", "SearchProposer", "LLMProposer"]


TEMPLATES = ("{f}", "mean({f}, {n})", "delta({f}, {n})", "std({f}, {n})")
WINDOWS = (3, 5, 10, 20)


class SearchProposer:
    """Deterministic default: a seeded walk over a template grid, then local
    window mutations around the strongest discovery results."""

    def __init__(self, seed: int = 0):
        self.seed = seed

    def propose(self, ctx: ProposalContext, k: int) -> list[Expr]:
        tried = {fb.expr for fb in ctx.history}
        grid = sorted({t.format(f=f, n=n) for t in TEMPLATES for f in ctx.fields for n in WINDOWS})
        np.random.default_rng(self.seed).shuffle(grid)
        best = sorted((fb for fb in ctx.history if fb.passed_discovery),
                      key=lambda fb: -abs(fb.discovery_t))
        mutations = [re.sub(r", \d+\)", f", {n})", fb.expr) for fb in best[:3] for n in WINDOWS]
        out: list[Expr] = []
        for text in mutations + grid:
            if text not in tried and text not in {str(e) for e in out}:
                out.append(parse(text, set(ctx.fields)))
            if len(out) == k:
                break
        return out


class LLMProposer:
    """Optional stub for a language model proposer. Never used by default or in tests.

    ``complete`` is any function that maps a prompt string to a reply string.
    Replies are parsed with the whitelisted grammar; anything else is dropped.
    """

    def __init__(self, complete: Callable[[str], str] | None = None):
        self.complete = complete

    def prompt(self, ctx: ProposalContext, k: int) -> str:
        lines = [f"{fb.expr}: discovery t={fb.discovery_t:+.2f}, "
                 f"{'passed' if fb.passed_discovery else 'failed'} the discovery gate"
                 for fb in ctx.history[-30:]]
        return (f"Propose {k} new factor expressions, one per line, using fields "
                f"{', '.join(ctx.fields)} and operators ref, mean, std, delta, neg, rank, "
                f"add, sub, mul, div. Lags must be zero or positive.\nDiscovery results so far:\n" + "\n".join(lines))

    def propose(self, ctx: ProposalContext, k: int) -> list[Expr]:
        if self.complete is None:
            raise RuntimeError("LLMProposer needs a model client; the default run uses SearchProposer")
        out = []
        for line in self.complete(self.prompt(ctx, k)).splitlines():
            try:
                out.append(parse(line.strip(), set(ctx.fields)))
            except ValueError:
                continue
        return out[:k]
