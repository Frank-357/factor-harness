"""Frozen portfolio check: backtest net of costs and cash / beta / alpha attribution."""

from __future__ import annotations

import numpy as np

TRADING_DAYS = 252


def backtest(factor: np.ndarray, returns: np.ndarray, rf: np.ndarray, days: tuple[int, int],
             direction: int, quantile: float, hold: int, cost_bps: float,
             invested: float = 1.0) -> dict:
    """Long-only, equal weight top quantile, rebalanced every ``hold`` days.

    Weights picked from the factor on day t are first earned on day t+2 (one
    day to trade). ``invested`` < 1 keeps the rest in cash at the risk free
    rate. Costs are ``cost_bps`` per side on every unit of turnover.
    Simplification: weights are held fixed between rebalances (no drift).
    """
    first, last = days
    n_stocks = returns.shape[1]
    w = np.zeros(n_stocks)
    gross, net, turns = [], [], []
    for day in range(first, last + 1):
        cost = 0.0
        if (day - first) % hold == 0:
            f = direction * factor[day - 2]
            ok = ~np.isnan(f)
            k = max(1, int(ok.sum() * quantile))
            new = np.zeros(n_stocks)
            new[np.argsort(np.where(ok, f, -np.inf))[-k:]] = 1.0 / k
            turn = float(np.abs(new - w).sum())
            turns.append(turn)
            cost = invested * turn * cost_bps / 1e4
            w = new
        g = invested * float(w @ returns[day]) + (1.0 - invested) * rf[day]
        gross.append(g)
        net.append(g - cost)
    gross, net = np.asarray(gross), np.asarray(net)
    return {"net": net, "gross": gross, "avg_turnover": float(np.mean(turns)),
            "cost_drag_ann": float((gross - net).mean() * TRADING_DAYS)}


def attribute(port: np.ndarray, market: np.ndarray, rf: np.ndarray, alpha_t_min: float) -> dict:
    """Split mean return into cash yield, market beta and residual alpha (CAPM OLS)."""
    ex, mx = port - rf, market - rf
    n, mx_bar = len(ex), mx.mean()
    sxx = float(((mx - mx_bar) ** 2).sum())
    beta = float(((mx - mx_bar) * (ex - ex.mean())).sum() / sxx)
    alpha = float(ex.mean() - beta * mx_bar)
    resid = ex - alpha - beta * mx
    s2 = float((resid**2).sum() / (n - 2))
    se_alpha = float(np.sqrt(s2 * (1.0 / n + mx_bar**2 / sxx)))
    alpha_t = alpha / se_alpha if se_alpha > 1e-12 else 0.0
    d = TRADING_DAYS
    return {
        "total_return_ann": float(port.mean() * d),
        "cash_ann": float(rf.mean() * d),
        "beta": beta,
        "beta_ann": float(beta * mx.mean() * d),
        "alpha_ann": alpha * d,
        "alpha_t": alpha_t,
        # mean / std of raw returns: inflated by cash yield, shown only as a warning
        "naive_ratio": float(port.mean() / port.std() * np.sqrt(d)),
        "sharpe": float(ex.mean() / ex.std() * np.sqrt(d)),
        "verdict": "alpha" if alpha_t >= alpha_t_min else "not_alpha",
    }
