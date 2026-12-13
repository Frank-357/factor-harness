"""Demo run on synthetic data: ``python -m factor_harness [--run-dir DIR]``.

Without ``--run-dir`` the holdout ledger goes to a temporary directory, so each
demo run is a new study. With ``--run-dir`` the ledger is kept, and running the
demo again on the same directory spends no new holdout looks.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from .data import make_panel
from .evaluator import portfolio
from .expr import parse
from .harness import Harness
from .proposer import SearchProposer


def _fmt(stats: dict | None) -> str:
    return "" if not stats else f"{stats['t']:+.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m factor_harness")
    parser.add_argument("--run-dir", type=Path, help="keep the holdout ledger here across runs")
    parser.add_argument("--seed", type=int, default=3, help="data seed for the synthetic panel")
    args = parser.parse_args()
    if args.run_dir is None:
        with tempfile.TemporaryDirectory() as tmp:
            demo(Path(tmp), args.seed, kept=False)
    else:
        demo(args.run_dir, args.seed, kept=True)


def demo(run_dir: Path, seed: int, kept: bool) -> None:
    panel = make_panel(seed=seed)
    harness = Harness(panel, run_dir)
    report = harness.run(SearchProposer(seed=0))
    cfg = harness.cfg

    print("SYNTHETIC DATA ONLY. Numbers below describe a simulated market.\n")
    print("Run summary:", report.summary(), "\n")
    print(f"{'#':>3}  {'expression':<26} {'disc t':>7} {'val t':>7} {'hold t':>7}  outcome")
    for t in report.trials:
        hold = t.holdout["stats"] if t.holdout else None
        print(f"{t.id:>3}  {t.expr:<26} {_fmt(t.discovery):>7} {_fmt(t.validation):>7} {_fmt(hold):>7}  {t.outcome}")

    print("\nAccepted factors, holdout year, long only top quintile, net of "
          f"{cfg.cost_bps_per_side:g} bps per side:")
    for t in report.accepted:
        a = t.holdout["attribution"]
        print(f"  {t.expr}: return {a['total_return_ann']:+.1%} = cash {a['cash_ann']:+.1%}"
              f" + beta {a['beta_ann']:+.1%} (beta {a['beta']:.2f}) + alpha {a['alpha_ann']:+.1%}"
              f" (t {a['alpha_t']:+.2f}); cost drag {t.holdout['cost_drag_ann']:.1%}/yr -> {a['verdict']}")

    # Negative controls on the research window only (no holdout rows are read).
    view = harness.research
    first = int(np.searchsorted(view.panel.dates, np.datetime64(cfg.splits["discovery"][0])))
    days = (first, len(view.panel.dates) - 1)
    mkt, rf = view.panel.market[first:], view.panel.rf[first:]
    print("\nNegative controls (2021-2022 research window):")
    beta_vals = parse("beta_hint")(view.panel)
    bt = portfolio.backtest(beta_vals, view.panel.returns, view.panel.rf, days, 1, cfg.quantile,
                            cfg.horizon_days, cfg.cost_bps_per_side)
    a = portfolio.attribute(bt["net"], mkt, rf, cfg.alpha_t_min)
    print(f"  high beta basket: return {a['total_return_ann']:+.1%}, beta {a['beta']:.2f},"
          f" alpha t {a['alpha_t']:+.2f} -> {a['verdict']}")
    flow_vals = parse("flow")(view.panel)
    for invested in (1.0, 0.25):
        bt = portfolio.backtest(flow_vals, view.panel.returns, view.panel.rf, days, 1, cfg.quantile,
                                cfg.horizon_days, cfg.cost_bps_per_side, invested=invested)
        a = portfolio.attribute(bt["net"], mkt, rf, cfg.alpha_t_min)
        print(f"  flow basket, {invested:.0%} invested: mean/std of raw returns {a['naive_ratio']:.2f},"
              f" Sharpe on excess returns {a['sharpe']:.2f}, alpha t {a['alpha_t']:+.2f}")
    where = "kept in --run-dir" if kept else "temporary; pass --run-dir DIR to keep it"
    print(f"\nHoldout looks this run: {len(report.holdout_log)}; recorded in the ledger for this study:"
          f" {report.ledger_looks} of {cfg.holdout_budget} ({where})")


if __name__ == "__main__":
    main()
