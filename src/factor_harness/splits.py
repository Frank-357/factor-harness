"""Time-split access control.

``SplitView`` hands an expression a panel that physically ends on the last day
of its split, so a discovery stage factor cannot read validation or holdout
rows even by accident. ``HoldoutVault`` owns the only full panel. Every look at
the holdout year is first written to an append only ledger file in the run
directory, and the vault reads that file again before each look, so the one
look per candidate rule and the budget hold across ``Harness`` instances and
processes, not only within one object.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .data import Panel
from .evaluator import core, portfolio
from .evaluator.core import EvalConfig
from .expr import Expr
from .guard import IntegrityError

LEDGER_NAME = "holdout_ledger.jsonl"
_GENESIS = "0" * 64


class HoldoutReuseError(RuntimeError):
    """The same candidate asked for a second look at the holdout split."""


class HoldoutBudgetError(RuntimeError):
    """The study has used up its holdout looks."""


class LedgerError(IntegrityError):
    """The holdout ledger was edited, or was written under different rules."""


class SplitView:
    def __init__(self, panel: Panel, cfg: EvalConfig, split: str, first: str | None = None):
        start, end = cfg.splits[split]
        self.cfg, self.split = cfg, (first or start, end)
        self.panel = panel.upto(end)  # nothing after the split end is visible
        self.label = core.forward_return(self.panel.returns, cfg.horizon_days)
        self.rows = core.sample_rows(self.panel.dates, self.label, self.split, cfg.horizon_days)

    def score(self, expr: Expr) -> tuple[dict, np.ndarray]:
        values = expr(self.panel)
        ics = core.daily_rank_ic(values, self.label, self.rows, self.cfg.min_stocks)
        return core.ic_stats(ics), values


def candidate_key(values: np.ndarray, rows: np.ndarray) -> str:
    """Fingerprint of a candidate: a hash of its daily cross sectional ranks on
    the research rows (no holdout rows). Expressions that order stocks the same
    way, in either direction, share a key: ``flow``, ``ref(flow, 0)``,
    ``rank(flow)``, ``add(flow, flow)`` and ``neg(flow)`` all count as one."""
    x = np.asarray(values, dtype=float)[rows]
    up = np.full(x.shape, -1, dtype=np.int64)
    down = np.full(x.shape, -1, dtype=np.int64)
    for i, row in enumerate(x):
        ok = np.isfinite(row)
        if ok.any():
            _, dense = np.unique(row[ok], return_inverse=True)
            up[i, ok] = dense
            down[i, ok] = dense.max() - dense
    return min(hashlib.sha256(a.tobytes()).hexdigest() for a in (up, down))


class HoldoutLedger:
    """Append-only JSON lines file; each line stores the hash of the line before it."""

    def __init__(self, path: Path, guard_fingerprint: str):
        self.path, self.guard_fingerprint = Path(path), guard_fingerprint

    def read(self) -> tuple[list[dict], str]:
        entries, tip = [], _GENESIS
        if self.path.exists():
            for n, line in enumerate(self.path.read_text().splitlines(), 1):
                entry = json.loads(line)
                if entry.get("prev") != tip:
                    raise LedgerError(f"{self.path.name} line {n} does not chain to the line before it")
                if entry.get("guard") != self.guard_fingerprint:
                    raise LedgerError(f"{self.path.name} line {n} was written under different guarded "
                                      "files; start a new study instead of changing rules mid study")
                tip = hashlib.sha256(line.encode()).hexdigest()
                entries.append(entry)
        return entries, tip

    def append(self, record: dict, tip: str) -> dict:
        record = {**record, "guard": self.guard_fingerprint, "prev": tip}
        line = json.dumps(record, sort_keys=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return record


class HoldoutVault:
    def __init__(self, panel: Panel, cfg: EvalConfig, ledger_path: Path, guard_fingerprint: str):
        self.panel, self.cfg = panel, cfg
        self.ledger = HoldoutLedger(ledger_path, guard_fingerprint)
        self.research = SplitView(panel, cfg, "validation", first=cfg.splits["discovery"][0])
        self.ledger.read()  # fail early on an edited ledger

    @property
    def log(self) -> list[dict]:
        """Every look recorded for this study, read from the ledger file."""
        return self.ledger.read()[0]

    def key(self, expr: Expr) -> str:
        return candidate_key(expr(self.research.panel), self.research.rows)

    def evaluate_once(self, expr: Expr, direction: int) -> dict:
        key = self.key(expr)
        entries, tip = self.ledger.read()  # read again: another instance may have looked
        if any(e["key"] == key or e["expr"] == str(expr) for e in entries):
            raise HoldoutReuseError(f"{expr} (or an expression that ranks stocks the same way) "
                                    "already used its holdout look")
        if len(entries) >= self.cfg.holdout_budget:
            raise HoldoutBudgetError(f"holdout budget of {self.cfg.holdout_budget} looks is used up")
        self.ledger.append({"n": len(entries) + 1, "key": key, "expr": str(expr), "direction": direction,
                            "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}, tip)

        view = SplitView(self.panel, self.cfg, "holdout")
        stats, values = view.score(expr)
        ok, sign, reason = core.gate(stats, self.cfg.holdout_t_min, direction)
        first = int(np.searchsorted(view.panel.dates, np.datetime64(view.split[0])))
        bt = portfolio.backtest(values, view.panel.returns, view.panel.rf,
                                (first, len(view.panel.dates) - 1), direction, self.cfg.quantile,
                                self.cfg.horizon_days, self.cfg.cost_bps_per_side)
        attr = portfolio.attribute(bt["net"], view.panel.market[first:], view.panel.rf[first:],
                                   self.cfg.alpha_t_min)
        return {"passed": ok, "reason": reason, "stats": stats, "turnover": bt["avg_turnover"],
                "cost_drag_ann": bt["cost_drag_ann"], "attribution": attr}
