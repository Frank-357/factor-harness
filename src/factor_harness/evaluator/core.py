"""Frozen evaluation rules: labels, rank IC statistics and the gates.

Every file in this package except ``proposer.py`` is hashed in ``MANIFEST``.
The harness refuses to run if any hash does not match (see ``guard.py``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np


@dataclass(frozen=True)
class EvalConfig:
    splits: MappingProxyType  # name -> (start, end), inclusive ISO dates
    horizon_days: int
    min_stocks: int
    discovery_t_min: float
    validation_t_min: float
    holdout_t_min: float
    max_abs_corr: float
    holdout_budget: int
    quantile: float
    cost_bps_per_side: float
    alpha_t_min: float

    @classmethod
    def load(cls, directory: Path) -> "EvalConfig":
        raw = json.loads((Path(directory) / "config.json").read_text())
        raw["splits"] = MappingProxyType({k: tuple(v) for k, v in raw["splits"].items()})
        return cls(**raw)


def forward_return(returns: np.ndarray, h: int) -> np.ndarray:
    """Return earned from the close of day t+1 to the close of day t+1+h.

    A signal known at the close of day t is traded one day later, so the label
    skips day t+1. Rows whose window runs past the end of the data are NaN,
    which also purges labels that would cross a split boundary.
    """
    growth = np.cumprod(1.0 + returns, axis=0)
    out = np.full(returns.shape, np.nan)
    t_len = len(returns)
    if t_len > h + 1:
        out[: t_len - h - 1] = growth[h + 1:] / growth[1: t_len - h] - 1.0
    return out


def sample_rows(dates: np.ndarray, label: np.ndarray, split: tuple[str, str], h: int) -> np.ndarray:
    """Row indices inside ``split``, spaced ``h`` days apart so labels never overlap."""
    start, end = np.datetime64(split[0]), np.datetime64(split[1])
    ok = (dates >= start) & (dates <= end) & ~np.isnan(label).all(axis=1)
    idx = np.flatnonzero(ok)
    return idx[::h]


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def daily_rank_ic(factor: np.ndarray, label: np.ndarray, rows: np.ndarray, min_stocks: int) -> np.ndarray:
    ics = []
    for i in rows:
        ok = ~np.isnan(factor[i]) & ~np.isnan(label[i])
        if ok.sum() >= min_stocks:
            ics.append(_spearman(factor[i, ok], label[i, ok]))
    ics = np.asarray(ics)
    return ics[~np.isnan(ics)]


def ic_stats(ics: np.ndarray) -> dict:
    n = len(ics)
    if n < 2 or ics.std(ddof=1) == 0:
        return {"n": n, "ic_mean": 0.0, "icir": 0.0, "t": 0.0}
    mean, std = float(ics.mean()), float(ics.std(ddof=1))
    return {"n": n, "ic_mean": mean, "icir": mean / std, "t": mean / std * np.sqrt(n)}


def gate(stats: dict, t_min: float, direction: int | None = None) -> tuple[bool, int, str]:
    """Pass if |t| >= t_min and, when a direction is fixed, the sign matches it."""
    if stats["n"] < 10:
        return False, 0, "too_few_observations"
    sign = 1 if stats["t"] > 0 else -1
    if direction is not None and sign != direction:
        return False, sign, "sign_flip"
    if abs(stats["t"]) < t_min:
        return False, sign, "weak"
    return True, sign, "pass"


def mean_rank_corr(f1: np.ndarray, f2: np.ndarray, rows: np.ndarray, min_stocks: int) -> float:
    """Average cross sectional Spearman correlation between two factors."""
    vals = []
    for i in rows:
        ok = ~np.isnan(f1[i]) & ~np.isnan(f2[i])
        if ok.sum() >= min_stocks:
            vals.append(_spearman(f1[i, ok], f2[i, ok]))
    vals = np.asarray(vals)
    vals = vals[~np.isnan(vals)]
    return float(vals.mean()) if len(vals) else 0.0
