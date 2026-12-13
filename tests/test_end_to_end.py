"""Full loop with the default deterministic proposer."""

import pytest

from factor_harness.data import make_panel
from factor_harness.harness import Harness
from factor_harness.proposer import LLMProposer, ProposalContext, SearchProposer, Feedback

NOT_SIGNAL = ("noise", "regime", "beta_hint")


def test_default_run(tmp_path, panel):
    harness = Harness(panel, tmp_path)
    report = harness.run(SearchProposer(seed=0))
    s = report.summary()
    assert s["trials"] == len(report.trials) == sum(s["outcomes"].values())
    assert s["holdout_looks"] == len(report.holdout_log) == sum(1 for t in report.trials if t.holdout)
    assert s["holdout_looks"] <= harness.cfg.holdout_budget
    accepted = [t.expr for t in report.accepted]
    assert "flow" in accepted
    assert not any(bad in e for e in accepted for bad in NOT_SIGNAL)
    assert any(t.outcome == "rejected_holdout_sign_flip" and "regime" in t.expr for t in report.trials)


def test_run_is_deterministic(tmp_path, panel):
    # two separate studies, each with its own holdout ledger
    a = Harness(panel, tmp_path / "a").run(SearchProposer(seed=0))
    b = Harness(panel, tmp_path / "b").run(SearchProposer(seed=0))
    assert [(t.expr, t.outcome) for t in a.trials] == [(t.expr, t.outcome) for t in b.trials]


def test_rerunning_the_same_study_spends_no_new_holdout_looks(tmp_path, panel):
    first = Harness(panel, tmp_path).run(SearchProposer(seed=0))
    again = Harness(panel, tmp_path).run(SearchProposer(seed=0))
    assert len(first.holdout_log) > 0 and again.holdout_log == []
    assert again.ledger_looks == len(first.holdout_log)
    looked = {t.expr for t in first.trials if t.holdout}
    assert all(t.outcome == "rejected_duplicate" for t in again.trials if t.expr in looked)


@pytest.mark.parametrize("seed", range(12))
def test_ground_truth_holds_across_data_seeds(tmp_path, seed):
    report = Harness(make_panel(seed=seed), tmp_path).run(SearchProposer(seed=0))
    accepted = [t.expr for t in report.accepted]
    assert any("flow" in e for e in accepted)
    assert not any(bad in e for e in accepted for bad in NOT_SIGNAL)


def test_llm_prompt_lists_discovery_results_and_nothing_later():
    ctx = ProposalContext(1, ("flow", "noise0"), (Feedback("flow", 5.8, True), Feedback("noise0", 0.4, False)))
    prompt = LLMProposer().prompt(ctx, 3)  # builds text only; no model is called
    assert "flow: discovery t=+5.80, passed the discovery gate" in prompt
    assert "noise0: discovery t=+0.40, failed the discovery gate" in prompt
    for later in ("validation", "holdout", "duplicate", "accepted", "rejected"):
        assert later not in prompt.lower()
