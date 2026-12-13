"""Synthetic daily stock panel with a known ground truth.

Nothing here is real market data. The generator plants a few behaviours so the
tests can check that the harness accepts and rejects the right things:

* ``flow``      a persistent characteristic that really predicts returns
* ``regime``    predicts returns until ``regime_break``, then the sign flips
* ``beta_hint`` a noisy reading of each stock's market beta (no alpha at all)
* ``noise0..3`` persistent fields with no link to returns
* ``close``     a price series built from the simulated returns
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class Panel:
    dates: np.ndarray  # datetime64[D], shape (T,)
    fields: Mapping[str, np.ndarray]  # name -> (T, N), read only mapping
    returns: np.ndarray  # (T, N) simple return from day t-1 close to day t close
    market: np.ndarray  # (T,) market return
    rf: np.ndarray  # (T,) daily risk free return

    def __post_init__(self):
        object.__setattr__(self, "fields", MappingProxyType(dict(self.fields)))

    def upto(self, end: str) -> "Panel":
        """Return a read only copy that contains no row after ``end``."""
        k = int(np.searchsorted(self.dates, np.datetime64(end), side="right"))

        def cut(a: np.ndarray) -> np.ndarray:
            out = a[:k].copy()
            out.setflags(write=False)
            return out

        return Panel(cut(self.dates), {n: cut(a) for n, a in self.fields.items()},
                     cut(self.returns), cut(self.market), cut(self.rf))


def _ar1(rng: np.random.Generator, phi: float, shape: tuple[int, int]) -> np.ndarray:
    x = np.empty(shape)
    x[0] = rng.normal(size=shape[1])
    shocks = rng.normal(scale=np.sqrt(1 - phi**2), size=shape)
    for t in range(1, shape[0]):
        x[t] = phi * x[t - 1] + shocks[t]
    return x


def _zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)


def make_panel(n_stocks: int = 200, start: str = "2020-07-01", end: str = "2023-12-31",
               regime_break: str = "2023-01-01", signal_bps: float = 5.0,
               seed: int = 3) -> Panel:
    rng = np.random.default_rng(seed)
    days = np.arange(np.datetime64(start), np.datetime64(end) + 1, dtype="datetime64[D]")
    dates = days[np.is_busday(days)]
    t_len, n = len(dates), n_stocks

    rf = np.full(t_len, 0.04 / 252)
    mkt_excess = rng.normal(0.08 / 252, 0.16 / np.sqrt(252), t_len)
    beta = rng.uniform(0.6, 1.4, n)

    flow = _ar1(rng, 0.9, (t_len, n))
    regime = _ar1(rng, 0.9, (t_len, n))
    noise = {f"noise{k}": _ar1(rng, 0.9, (t_len, n)) for k in range(4)}
    flip = np.where(dates >= np.datetime64(regime_break), -1.0, 1.0)

    alpha = np.zeros((t_len, n))
    k = signal_bps / 1e4
    alpha[1:] = k * _zscore(flow[:-1]) + k * flip[1:, None] * _zscore(regime[:-1])
    idio = rng.normal(0.0, 0.015, (t_len, n))
    returns = rf[:, None] + beta[None, :] * mkt_excess[:, None] + alpha + idio

    fields = {
        "close": 50.0 * np.cumprod(1.0 + returns, axis=0),
        "flow": flow,
        "regime": regime,
        "beta_hint": np.broadcast_to(beta + rng.normal(0, 0.05, n), (t_len, n)).copy(),
        **noise,
    }
    return Panel(dates, fields, returns, rf + mkt_excess, rf)
