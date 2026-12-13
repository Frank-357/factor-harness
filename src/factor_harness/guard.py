"""Integrity check for every module that enforces a rule.

``MANIFEST`` records a SHA-256 hash for each guarded file in the package: the
evaluator (config, labels, gates, backtest), the split views and holdout vault,
the research loop, the expression parser, the data panel, the proposer
interface, this module and the demo entry point. The only file left out is
``proposer.py``: editing it cannot change what the guarded files say, and the
harness only takes text from a proposer and parses it again.

What this check does not do: it detects edits to rule files on disk, not code
that runs in the same Python process. A proposer module (this one or a user's
own) is imported into that process and could patch a gate function in memory
at import time without touching any guarded file. Isolating that needs the
proposer to run in a separate process that returns only text; the prototype
does not do this (see README, Limitations).

The harness calls :func:`verify_integrity` when it is built and again before
every run, so an edited threshold, split date, gate call or scoring function
stops the run before any candidate is scored. Updating the hashes is a human
step: ``python -m factor_harness.guard --rehash``, committed and reviewed.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
EVALUATOR_DIR = PACKAGE_DIR / "evaluator"
UNGUARDED = frozenset({"proposer.py"})


class IntegrityError(RuntimeError):
    """A guarded file on disk does not match its recorded hash."""


def guarded_files(package_dir: Path = PACKAGE_DIR) -> list[str]:
    root = Path(package_dir)
    out = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if path.is_dir() or any(p.startswith(".") or p == "__pycache__" for p in rel.parts):
            continue
        name = rel.as_posix()
        if name == "MANIFEST" or name in UNGUARDED or name.endswith(".pyc"):
            continue
        out.append(name)
    return out


def file_hashes(package_dir: Path = PACKAGE_DIR) -> dict[str, str]:
    root = Path(package_dir)
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in guarded_files(root)}


def manifest_text(hashes: dict[str, str]) -> str:
    return "".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items()))


def fingerprint(package_dir: Path = PACKAGE_DIR) -> str:
    """One hash for the whole guarded set; written into every holdout ledger entry."""
    return hashlib.sha256(manifest_text(file_hashes(package_dir)).encode()).hexdigest()


def verify_integrity(package_dir: Path = PACKAGE_DIR) -> str:
    manifest = Path(package_dir) / "MANIFEST"
    if not manifest.exists():
        raise IntegrityError(f"missing {manifest.name}")
    expected = {}
    for line in manifest.read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            expected[name] = digest
    actual = file_hashes(package_dir)
    problems = [f"changed: {n}" for n in sorted(expected.keys() & actual.keys()) if expected[n] != actual[n]]
    problems += [f"missing: {n}" for n in sorted(expected.keys() - actual.keys())]
    problems += [f"not in MANIFEST: {n}" for n in sorted(actual.keys() - expected.keys())]
    if problems:
        raise IntegrityError("guarded files do not match MANIFEST (" + "; ".join(problems) + ")")
    return fingerprint(package_dir)


if __name__ == "__main__":
    if sys.argv[1:] == ["--rehash"]:
        (PACKAGE_DIR / "MANIFEST").write_text(manifest_text(file_hashes()))
        print("MANIFEST updated; commit it together with the guarded change.")
    else:
        print(verify_integrity())
