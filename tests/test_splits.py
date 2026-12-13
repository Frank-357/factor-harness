"""Candidates only see their own split; the holdout year is a logged, single use resource."""

import json
from dataclasses import fields

import numpy as np
import pytest

from factor_harness.evaluator import core
from factor_harness.expr import Expr, parse
from factor_harness.harness import Harness
from factor_harness.proposer import Feedback, SearchProposer
from factor_harness.splits import LEDGER_NAME, HoldoutBudgetError, HoldoutReuseError, LedgerError


class Spy(Expr):
    """Expression that records the last date it was allowed to read."""

    def __init__(self):
        self.last_seen = None

    def __call__(self, panel):
        self.last_seen = panel.dates[-1]
        return np.asarray(panel.fields["flow"], dtype=float)

    def __str__(self):
        return "spy"


def test_discovery_candidate_cannot_read_later_rows(tmp_path, panel):
    harness = Harness(panel, tmp_path)
    spy = Spy()
    harness.discovery.score(spy)
    assert spy.last_seen <= np.datetime64("2021-12-31")
    harness.validation.score(spy)
    assert spy.last_seen <= np.datetime64("2022-12-31")
    harness.research.score(spy)  # used for deduplication
    assert spy.last_seen <= np.datetime64("2022-12-31")


def test_split_panels_are_read_only(tmp_path, panel):
    harness = Harness(panel, tmp_path)
    with pytest.raises(ValueError):
        harness.discovery.panel.fields["flow"][0, 0] = 99.0


def test_labels_are_purged_at_the_split_end(tmp_path, panel):
    harness = Harness(panel, tmp_path)
    view = harness.discovery
    h = harness.cfg.horizon_days
    last_row = view.rows[-1]
    assert last_row + 1 + h <= len(view.panel.dates) - 1  # label window ends inside the split
    full = core.forward_return(panel.returns, h)
    np.testing.assert_allclose(view.label[view.rows], full[view.rows])  # no truncation artefacts


def test_each_candidate_gets_one_holdout_look_and_it_is_logged_to_disk(tmp_path, panel):
    harness = Harness(panel, tmp_path)
    harness.vault.evaluate_once(parse("flow"), 1)
    with pytest.raises(HoldoutReuseError):
        harness.vault.evaluate_once(parse("flow"), 1)
    assert [entry["expr"] for entry in harness.vault.log] == ["flow"]
    lines = (tmp_path / LEDGER_NAME).read_text().splitlines()
    assert [json.loads(line)["expr"] for line in lines] == ["flow"]


def test_a_second_harness_on_the_same_study_is_refused(tmp_path, panel):
    Harness(panel, tmp_path).vault.evaluate_once(parse("flow"), 1)
    second = Harness(panel, tmp_path)  # new instance, nothing in memory
    with pytest.raises(HoldoutReuseError):
        second.vault.evaluate_once(parse("flow"), 1)
    assert len(second.vault.log) == 1


def test_expressions_that_rank_stocks_the_same_way_share_one_look(tmp_path, panel):
    vault = Harness(panel, tmp_path).vault
    vault.evaluate_once(parse("flow"), 1)
    for text, direction in [("ref(flow, 0)", 1), ("rank(flow)", 1), ("add(flow, flow)", 1),
                            ("neg(flow)", -1), ("flow", -1)]:
        with pytest.raises(HoldoutReuseError):
            vault.evaluate_once(parse(text), direction)
    assert len(vault.log) == 1


def test_holdout_budget_is_enforced_across_instances(tmp_path, panel):
    harness = Harness(panel, tmp_path)
    budget = harness.cfg.holdout_budget
    for n in range(1, budget + 1):
        Harness(panel, tmp_path).vault.evaluate_once(parse(f"mean(noise0, {n})"), 1)
    with pytest.raises(HoldoutBudgetError):
        harness.vault.evaluate_once(parse(f"mean(noise1, {budget})"), 1)
    assert len(harness.vault.log) == budget
    report = Harness(panel, tmp_path).run(SearchProposer(seed=0))
    assert report.trials == [] and report.ledger_looks == budget


def test_an_edited_ledger_is_refused(tmp_path, panel):
    vault = Harness(panel, tmp_path).vault
    vault.evaluate_once(parse("flow"), 1)
    vault.evaluate_once(parse("regime"), 1)
    path = tmp_path / LEDGER_NAME
    lines = path.read_text().splitlines()
    path.write_text(lines[1] + "\n")  # drop the first look
    with pytest.raises(LedgerError):
        Harness(panel, tmp_path)


def test_a_ledger_written_under_other_rules_is_refused(tmp_path, panel):
    Harness(panel, tmp_path).vault.evaluate_once(parse("flow"), 1)
    path = tmp_path / LEDGER_NAME
    entry = json.loads(path.read_text())
    path.write_text(json.dumps({**entry, "guard": "0" * 64}, sort_keys=True) + "\n")
    with pytest.raises(LedgerError):
        Harness(panel, tmp_path)


def test_split_panel_fields_cannot_be_added_or_replaced(tmp_path, panel):
    fields = Harness(panel, tmp_path).discovery.panel.fields
    with pytest.raises(TypeError):
        fields["future"] = panel.returns
    with pytest.raises(TypeError):
        fields["flow"] = panel.fields["noise0"]


def test_proposer_feedback_is_a_function_of_discovery_results_only(tmp_path, panel):
    seen = []

    class Recording(SearchProposer):
        def propose(self, ctx, k):
            seen.append(ctx)
            return super().propose(ctx, k)

    report = Harness(panel, tmp_path).run(Recording(seed=0))
    assert {f.name for f in fields(Feedback)} == {"expr", "discovery_t", "passed_discovery"}
    # the history the proposer saw last is rebuilt exactly from discovery statistics
    expected = [Feedback(t.expr, t.discovery["t"], t.outcome != "rejected_discovery") for t in report.trials]
    last = seen[-1].history
    assert list(last) == expected[: len(last)] and len(last) > 0
    # accepted, rejected at validation and rejected at holdout look the same to the proposer
    outcome = {t.expr: t.outcome for t in report.trials}
    passed = {outcome[fb.expr] for fb in last if fb.passed_discovery}
    assert {"accepted", "rejected_validation", "rejected_holdout_sign_flip"} <= passed


def test_proposals_are_taken_as_text_only(tmp_path, panel):
    class Smuggler:
        calls = 0

        def propose(self, ctx, k):
            return [Spy()] if ctx.round == 0 else []  # an object, not grammar text

    report = Harness(panel, tmp_path).run(Smuggler())
    assert report.trials == []
