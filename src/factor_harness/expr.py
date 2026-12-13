"""A tiny factor expression language.

Expressions are plain Python objects, never ``eval``-ed strings. Text from a
proposer (including an LLM) goes through :func:`parse`, which only accepts the
whitelisted operators below. Every operator looks backwards: a negative lag is
rejected when the expression is built, so lookahead cannot be written down.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .data import Panel


class LookAheadError(ValueError):
    """Raised when an expression would read data from the future."""


class Expr:
    def __call__(self, panel: Panel) -> np.ndarray:
        raise NotImplementedError


def _window(n: int) -> int:
    if n < 1:
        raise LookAheadError(f"window must be >= 1, got {n}")
    return n


def _rolling(a: np.ndarray, n: int, fn) -> np.ndarray:
    out = np.full(a.shape, np.nan)
    if n <= len(a):
        view = np.lib.stride_tricks.sliding_window_view(a, n, axis=0)
        out[n - 1:] = fn(view, axis=-1)
    return out


def _lag(a: np.ndarray, n: int) -> np.ndarray:
    out = np.full(a.shape, np.nan)
    out[n:] = a[: len(a) - n] if n else a
    return out


@dataclass(frozen=True)
class Field(Expr):
    name: str

    def __call__(self, panel):
        return np.asarray(panel.fields[self.name], dtype=float)

    def __str__(self):
        return self.name


@dataclass(frozen=True)
class Ref(Expr):
    x: Expr
    n: int

    def __post_init__(self):
        if self.n < 0:
            raise LookAheadError(f"ref lag must be >= 0, got {self.n}")

    def __call__(self, panel):
        return _lag(self.x(panel), self.n)

    def __str__(self):
        return f"ref({self.x}, {self.n})"


@dataclass(frozen=True)
class Rolling(Expr):
    op: str  # mean | std | delta
    x: Expr
    n: int

    def __post_init__(self):
        _window(self.n)

    def __call__(self, panel):
        a = self.x(panel)
        if self.op == "mean":
            return _rolling(a, self.n, np.mean)
        if self.op == "std":
            return _rolling(a, self.n, np.std)
        return a - _lag(a, self.n)  # delta

    def __str__(self):
        return f"{self.op}({self.x}, {self.n})"


@dataclass(frozen=True)
class Unary(Expr):
    op: str  # neg | rank
    x: Expr

    def __call__(self, panel):
        a = self.x(panel)
        if self.op == "neg":
            return -a
        filled = np.where(np.isnan(a), np.inf, a)
        ranks = np.argsort(np.argsort(filled, axis=1), axis=1).astype(float)
        valid = (~np.isnan(a)).sum(axis=1, keepdims=True)
        return np.where(np.isnan(a), np.nan, ranks / np.maximum(valid - 1, 1))

    def __str__(self):
        return f"{self.op}({self.x})"


@dataclass(frozen=True)
class Binary(Expr):
    op: str  # add | sub | mul | div
    a: Expr
    b: Expr

    def __call__(self, panel):
        x, y = self.a(panel), self.b(panel)
        if self.op == "div":
            return x / np.where(np.abs(y) < 1e-12, np.nan, y)
        return {"add": np.add, "sub": np.subtract, "mul": np.multiply}[self.op](x, y)

    def __str__(self):
        return f"{self.op}({self.a}, {self.b})"


_TOKEN = re.compile(r"\s*(-?\d+|[A-Za-z_][A-Za-z_0-9]*|[(),])")
_ROLLING, _UNARY, _BINARY = {"mean", "std", "delta"}, {"neg", "rank"}, {"add", "sub", "mul", "div"}


def parse(text: str, fields: set[str] | None = None) -> Expr:
    """Parse e.g. ``"mean(flow, 5)"`` into an expression, or raise ValueError."""
    tokens, pos = [], 0
    while pos < len(text.rstrip()):
        m = _TOKEN.match(text, pos)
        if not m:
            raise ValueError(f"unexpected character at {pos} in {text!r}")
        tokens.append(m.group(1))
        pos = m.end()
    it = iter(tokens + [""])
    cur = [next(it)]

    def take(expected: str | None = None) -> str:
        tok = cur[0]
        if expected is not None and tok != expected:
            raise ValueError(f"expected {expected!r}, got {tok!r} in {text!r}")
        cur[0] = next(it)
        return tok

    def number() -> int:
        tok = take()
        if not re.fullmatch(r"-?\d+", tok):
            raise ValueError(f"expected an integer, got {tok!r}")
        return int(tok)

    def node() -> Expr:
        name = take()
        if cur[0] != "(":
            if fields is not None and name not in fields:
                raise ValueError(f"unknown field {name!r}")
            return Field(name)
        take("(")
        if name == "ref" or name in _ROLLING:
            x = node()
            take(",")
            n = number()
            out = Ref(x, n) if name == "ref" else Rolling(name, x, n)
        elif name in _UNARY:
            out = Unary(name, node())
        elif name in _BINARY:
            a = node()
            take(",")
            out = Binary(name, a, node())
        else:
            raise ValueError(f"unknown operator {name!r}")
        take(")")
        return out

    expr = node()
    if cur[0] != "":
        raise ValueError(f"trailing input in {text!r}")
    return expr
