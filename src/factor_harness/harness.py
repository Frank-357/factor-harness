"""The research loop: propose, score on discovery, confirm on validation,
deduplicate, then spend one holdout look per surviving candidate.

Proposals are taken as text and parsed again with the whitelisted grammar, so
a proposer cannot hand the harness an executable object. Text that does not
parse and exact repeats within a run are dropped before scoring and are not
counted as trials. Every other count in a :class:`RunReport` is derived from
the trial log and the holdout ledger, never from a separate counter.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .data import Panel
from .evaluator import core
from .evaluator.core import EvalConfig
from .expr import Expr, parse
from .guard import PACKAGE_DIR, IntegrityError, verify_integrity
from .interface import Feedback, ProposalContext, Proposer
from .splits import LEDGER_NAME, HoldoutVault, SplitView


@dataclass(frozen=True)
class Trial:
    id: int
    expr: str
    outcome: str  # see Harness._evaluate
    discovery: dict
    validation: dict | None = None
    max_corr: float | None = None
    holdout: dict | None = None


@dataclass
class RunReport:
    trials: list[Trial] = field(default_factory=list)
    holdout_log: list[dict] = field(default_factory=list)  # ledger entries added by this run
    ledger_looks: int = 0  # looks recorded for the whole study, this run included

    @property
    def accepted(self) -> list[Trial]:
        return [t for t in self.trials if t.outcome == "accepted"]

    def summary(self) -> dict:
        return {"trials": len(self.trials), "holdout_looks": len(self.holdout_log),
                "outcomes": dict(sorted(Counter(t.outcome for t in self.trials).items()))}


class Harness:
    """``run_dir`` holds the holdout ledger for one study. A new harness on the
    same ``run_dir`` continues that study: same budget, same looks already spent."""

    def __init__(self, panel: Panel, run_dir: Path, package_dir: Path = PACKAGE_DIR):
        self.package_dir = Path(package_dir)
        self.guard_fingerprint = verify_integrity(self.package_dir)
        self.cfg = EvalConfig.load(self.package_dir / "evaluator")
        self.fields = tuple(panel.fields)
        self.discovery = SplitView(panel, self.cfg, "discovery")
        self.validation = SplitView(panel, self.cfg, "validation")
        # discovery + validation window, used for deduplication (no holdout rows)
        self.research = SplitView(panel, self.cfg, "validation", first=self.cfg.splits["discovery"][0])
        self.vault = HoldoutVault(panel, self.cfg, Path(run_dir) / LEDGER_NAME, self.guard_fingerprint)
        self._pool: dict[str, np.ndarray] = {}  # every candidate that reached holdout in this study

    def _check(self) -> None:
        if verify_integrity(self.package_dir) != self.guard_fingerprint:
            raise IntegrityError("guarded files changed since this harness was built")

    def _sync_pool(self) -> None:
        for entry in self.vault.log:
            if entry["key"] not in self._pool:
                self._pool[entry["key"]] = parse(entry["expr"], set(self.fields))(self.research.panel)

    def run(self, proposer: Proposer, rounds: int = 4, per_round: int = 16) -> RunReport:
        self._check()  # checked again before every run, before the proposer is called
        start = len(self.vault.log)
        report = RunReport()
        feedback: list[Feedback] = []
        seen: set[str] = set()
        for r in range(rounds):
            if len(self.vault.log) >= self.cfg.holdout_budget:
                break
            ctx = ProposalContext(r, self.fields, tuple(feedback))
            for item in proposer.propose(ctx, per_round):
                try:
                    expr = parse(str(item), set(self.fields))
                except ValueError:
                    continue
                if str(expr) in seen:
                    continue
                seen.add(str(expr))
                trial = self._evaluate(len(report.trials) + 1, expr)
                report.trials.append(trial)
                # discovery results only; validation, deduplication and holdout stay hidden
                feedback.append(Feedback(str(expr), trial.discovery["t"],
                                         trial.outcome != "rejected_discovery"))
                if len(self.vault.log) >= self.cfg.holdout_budget:
                    break
        log = self.vault.log
        report.holdout_log, report.ledger_looks = log[start:], len(log)
        return report

    def _evaluate(self, trial_id: int, expr: Expr) -> Trial:
        cfg = self.cfg
        d_stats, _ = self.discovery.score(expr)
        ok, direction, _ = core.gate(d_stats, cfg.discovery_t_min)
        if not ok:
            return Trial(trial_id, str(expr), "rejected_discovery", d_stats)

        v_stats, _ = self.validation.score(expr)
        ok, _, _ = core.gate(v_stats, cfg.validation_t_min, direction)
        if not ok:
            return Trial(trial_id, str(expr), "rejected_validation", d_stats, v_stats)

        self._sync_pool()
        values = expr(self.research.panel)
        corrs = [abs(core.mean_rank_corr(values, other, self.research.rows, cfg.min_stocks))
                 for other in self._pool.values()]
        max_corr = max(corrs, default=0.0)
        if max_corr >= cfg.max_abs_corr:
            return Trial(trial_id, str(expr), "rejected_duplicate", d_stats, v_stats, max_corr)

        result = self.vault.evaluate_once(expr, direction)
        self._sync_pool()
        outcome = "accepted" if result["passed"] else f"rejected_holdout_{result['reason']}"
        return Trial(trial_id, str(expr), outcome, d_stats, v_stats, max_corr, result)
