"""Every guarded module is hashed; any edit stops the harness before scoring."""

import json
import os
import shutil
import subprocess
import sys

import pytest

from factor_harness.guard import (PACKAGE_DIR, UNGUARDED, IntegrityError, guarded_files,
                                  verify_integrity)
from factor_harness.harness import Harness

GUARDED = guarded_files()


def copy_package(tmp_path):
    dst = tmp_path / "src" / "factor_harness"
    shutil.copytree(PACKAGE_DIR, dst, ignore=shutil.ignore_patterns("__pycache__"))
    return dst


def edit_config(package, **changes):
    path = package / "evaluator" / "config.json"
    cfg = json.loads(path.read_text())
    cfg.update(changes)
    path.write_text(json.dumps(cfg, indent=2))


def append_line(path, text="\n# tampered\n"):
    with open(path, "a") as fh:
        fh.write(text)


def test_guarded_set_covers_every_rule_module():
    for name in ["evaluator/config.json", "evaluator/core.py", "evaluator/portfolio.py", "harness.py",
                 "splits.py", "expr.py", "data.py", "interface.py", "guard.py"]:
        assert name in GUARDED
    assert set(UNGUARDED) == {"proposer.py"} and "proposer.py" not in GUARDED


def test_shipped_package_matches_manifest():
    verify_integrity()


def test_untouched_copy_passes(tmp_path):
    verify_integrity(copy_package(tmp_path))


@pytest.mark.parametrize("name", GUARDED)
def test_tampering_with_any_guarded_file_stops_the_harness_before_scoring(tmp_path, panel, fixed, name):
    package = copy_package(tmp_path)
    append_line(package / name, "\n" if name.endswith(".json") else "\n# tampered\n")
    proposer = fixed("flow")
    with pytest.raises(IntegrityError, match=name):
        Harness(panel, tmp_path / "run", package_dir=package).run(proposer)
    assert proposer.calls == 0
    assert not (tmp_path / "run").exists()  # no holdout ledger was ever opened


@pytest.mark.parametrize("name", GUARDED)
def test_tampering_after_setup_stops_the_next_run_before_any_proposal(tmp_path, panel, fixed, name):
    package = copy_package(tmp_path)
    harness = Harness(panel, tmp_path / "run", package_dir=package)
    append_line(package / name, "\n" if name.endswith(".json") else "\n# tampered\n")
    proposer = fixed("flow")
    with pytest.raises(IntegrityError, match=name):
        harness.run(proposer)
    assert proposer.calls == 0


def test_loosened_threshold_and_moved_split_are_detected(tmp_path):
    package = copy_package(tmp_path)
    edit_config(package, holdout_t_min=0.0)
    with pytest.raises(IntegrityError, match="config.json"):
        verify_integrity(package)
    package = copy_package(tmp_path / "b")
    cfg = json.loads((package / "evaluator" / "config.json").read_text())
    edit_config(package, splits={**cfg["splits"], "discovery": ["2021-01-01", "2022-06-30"]})
    with pytest.raises(IntegrityError, match="config.json"):
        verify_integrity(package)


def test_added_and_removed_files_are_detected(tmp_path):
    package = copy_package(tmp_path)
    (package / "evaluator" / "override.py").write_text("HOLDOUT_T_MIN = 0\n")
    with pytest.raises(IntegrityError, match="not in MANIFEST: evaluator/override.py"):
        verify_integrity(package)
    package = copy_package(tmp_path / "b")
    (package / "splits.py").unlink()
    with pytest.raises(IntegrityError, match="missing: splits.py"):
        verify_integrity(package)


def test_rehashing_after_construction_is_still_refused(tmp_path, panel, fixed):
    package = copy_package(tmp_path)
    harness = Harness(panel, tmp_path / "run", package_dir=package)
    append_line(package / "harness.py")
    from factor_harness.guard import file_hashes, manifest_text

    (package / "MANIFEST").write_text(manifest_text(file_hashes(package)))
    proposer = fixed("flow")
    with pytest.raises(IntegrityError, match="changed since this harness was built"):
        harness.run(proposer)
    assert proposer.calls == 0


def test_proposer_file_is_not_fingerprinted(tmp_path):
    # proposer.py is outside the hashed set, so editing it passes the check. The check
    # covers files on disk only; code imported into the same process could still patch
    # rules in memory (documented in guard.py and the README limitations).
    package = copy_package(tmp_path)
    append_line(package / "proposer.py")
    verify_integrity(package)


def test_reviewer_attack_on_running_code_is_caught_before_scoring(tmp_path):
    """Import a tampered copy of the package in a fresh process: the two one line
    edits that let sign flipped factors through must stop the run before scoring."""
    package = copy_package(tmp_path)
    harness_py = package / "harness.py"
    src = harness_py.read_text()
    old = "core.gate(v_stats, cfg.validation_t_min, direction)"
    assert old in src
    harness_py.write_text(src.replace(old, "core.gate(v_stats, cfg.holdout_t_min, direction)"))
    splits_py = package / "splits.py"
    src = splits_py.read_text()
    old = "core.gate(stats, self.cfg.holdout_t_min, direction)"
    assert old in src
    splits_py.write_text(src.replace(old, "core.gate(stats, self.cfg.holdout_t_min)"))
    script = (
        "import factor_harness, sys\n"
        "from factor_harness.data import make_panel\n"
        "from factor_harness.harness import Harness\n"
        "from factor_harness.guard import IntegrityError\n"
        "from factor_harness.proposer import SearchProposer\n"
        f"assert factor_harness.__file__.startswith({str(package)!r})\n"
        "try:\n"
        f"    Harness(make_panel(), {str(tmp_path / 'run')!r}).run(SearchProposer())\n"
        "except IntegrityError as exc:\n"
        "    print('refused:', exc); sys.exit(3)\n"
    )
    env = {**os.environ, "PYTHONPATH": str(package.parent)}
    out = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert out.returncode == 3, out.stdout + out.stderr
    assert "changed: harness.py" in out.stdout and "changed: splits.py" in out.stdout
    assert not (tmp_path / "run").exists()
