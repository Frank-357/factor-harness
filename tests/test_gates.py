"""Gate behaviour on factors whose ground truth is known."""

import pytest

from factor_harness.evaluator import core
from factor_harness.expr import Field, LookAheadError, Ref, parse
from factor_harness.harness import Harness


def run(tmp_path, panel, fixed, *texts):
    harness = Harness(panel, tmp_path)
    report = harness.run(fixed(*texts), rounds=1)
    return report, harness


def test_planted_signal_is_accepted(tmp_path, panel, fixed):
    report, _ = run(tmp_path, panel, fixed, "flow")
    assert report.trials[0].outcome == "accepted"


def test_sign_flipped_factor_is_rejected_at_holdout(tmp_path, panel, fixed):
    report, _ = run(tmp_path, panel, fixed, "regime")
    trial = report.trials[0]
    assert trial.discovery["t"] > 0 and trial.validation["t"] > 0
    assert trial.holdout["stats"]["t"] < 0
    assert trial.outcome == "rejected_holdout_sign_flip"


@pytest.mark.parametrize("name", ["noise0", "noise1", "noise2", "noise3"])
def test_pure_noise_is_not_accepted(tmp_path, panel, fixed, name):
    report, _ = run(tmp_path, panel, fixed, name)
    assert report.trials[0].outcome in {"rejected_discovery", "rejected_validation"}


def test_near_duplicate_of_an_accepted_factor_is_rejected(tmp_path, panel, fixed):
    report, _ = run(tmp_path, panel, fixed, "flow", "mean(flow, 3)")
    first, second = report.trials
    assert first.outcome == "accepted"
    assert second.outcome == "rejected_duplicate" and second.max_corr >= 0.7


def test_variant_of_a_holdout_failure_cannot_take_another_look(tmp_path, panel, fixed):
    report, harness = run(tmp_path, panel, fixed, "regime", "mean(regime, 3)")
    assert report.trials[1].outcome == "rejected_duplicate"
    assert len(harness.vault.log) == 1


def test_sign_gate_rejects_direction_change():
    ok, sign, reason = core.gate({"n": 50, "t": -3.0}, 1.5, direction=1)
    assert (ok, sign, reason) == (False, -1, "sign_flip")


def test_look_ahead_cannot_be_expressed():
    with pytest.raises(LookAheadError):
        Ref(Field("flow"), -1)
    with pytest.raises(LookAheadError):
        parse("ref(flow, -1)")
    with pytest.raises(LookAheadError):
        parse("mean(flow, 0)")


def test_parser_rejects_anything_outside_the_grammar():
    for text in ["__import__('os')", "flow; drop", "exec(flow)", "mean(flow 5)"]:
        with pytest.raises(ValueError):
            parse(text)
    with pytest.raises(ValueError):
        parse("secret_field", fields={"flow"})
