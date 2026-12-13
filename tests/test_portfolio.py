"""Costs and attribution: beta and cash are never reported as alpha."""

import numpy as np

from factor_harness.evaluator import portfolio
from factor_harness.expr import parse
from factor_harness.harness import Harness

N = 500
RF = np.full(N, 0.04 / 252)


def market(seed=1):
    return RF + np.random.default_rng(seed).normal(0.0004, 0.01, N)


def test_pure_market_beta_is_not_reported_as_alpha():
    mkt = market()
    noise = np.random.default_rng(2).normal(0, 0.002, N)
    port = RF + 1.3 * (mkt - RF) + noise
    a = portfolio.attribute(port, mkt, RF, alpha_t_min=2.0)
    assert abs(a["beta"] - 1.3) < 0.05
    assert a["verdict"] == "not_alpha" and abs(a["alpha_t"]) < 2


def test_genuine_residual_return_is_detected():
    mkt = market()
    noise = np.random.default_rng(3).normal(0, 0.002, N)
    port = RF + (mkt - RF) + 0.0006 + noise
    a = portfolio.attribute(port, mkt, RF, alpha_t_min=2.0)
    assert a["verdict"] == "alpha" and a["alpha_t"] > 2


def test_cash_inflates_the_naive_ratio_but_not_the_sharpe_ratio():
    mkt = market()
    noise = np.random.default_rng(4).normal(0, 0.0005, N)
    port = 0.25 * mkt + 0.75 * RF + noise  # mostly cash
    a = portfolio.attribute(port, mkt, RF, alpha_t_min=2.0)
    assert a["naive_ratio"] > a["sharpe"] + 0.5
    assert abs(a["beta"] - 0.25) < 0.02
    assert a["verdict"] == "not_alpha"


def test_transaction_costs_scale_with_turnover(tmp_path, panel):
    view = Harness(panel, tmp_path).research
    days = (300, len(view.panel.dates) - 1)
    args = (view.panel.returns, view.panel.rf, days, 1, 0.2, 5)
    flow = parse("flow")(view.panel)
    free = portfolio.backtest(flow, *args, cost_bps=0.0)
    five = portfolio.backtest(flow, *args, cost_bps=5.0)
    ten = portfolio.backtest(flow, *args, cost_bps=10.0)
    np.testing.assert_allclose(free["gross"], five["gross"])
    assert free["cost_drag_ann"] == 0.0
    assert five["net"].sum() < free["net"].sum()
    np.testing.assert_allclose(ten["cost_drag_ann"], 2 * five["cost_drag_ann"])
    static = portfolio.backtest(parse("beta_hint")(view.panel), *args, cost_bps=5.0)
    assert static["cost_drag_ann"] < five["cost_drag_ann"] / 10  # buy once, then hold
