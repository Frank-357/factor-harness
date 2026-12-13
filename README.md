# factor-harness

A small, runnable demonstration of an **evaluation harness for factor research run by AI agents**: a
proposer (a search routine, or optionally a language model) suggests factor expressions as text, and
a fingerprinted set of rule modules decides whether each one survives discovery, validation and
holdout tests on separate time periods.

Everything here runs on **synthetic data** with a known ground truth. No market data, no licensed data,
and no results from a real strategy are included.

## Why this exists

I built a larger private research system on Microsoft Qlib (Feb – Jul 2026) in which an LLM agent
proposed factor expressions and a fixed evaluation script scored them, following the structure of
Karpathy's autoresearch loop. I designed the framework and the evaluation rules, and agents ran the
search. The search itself was easy to scale. Keeping the results honest was the hard part:

- A documented holdout rule existed only in the instructions, not in code. When it was finally
  enforced, **197 of 670 archived factors (29%) failed it**, 194 of them because the sign of their
  predictive relationship flipped in the holdout year.
- An earlier cleanup had already removed 144 such factors. A merge from the cloud branch quietly
  brought 123 of them back within three days. A data fix without an invariant enforced in code does
  not stay fixed.
- The best backtest's headline ratio came mostly from the cash it held and from market and style
  exposure, not from stock selection. Formal multiple testing checks did not support statistically
  significant alpha.

This repository rebuilds the guard rails I wish the original had from the start, in a few hundred
lines, so the design can be read and tested in one sitting. The longer account is in
[docs/case_study.md](docs/case_study.md).

## Design

```mermaid
flowchart LR
    P["Proposer<br/>(search or LLM)"] -->|expression text| X["Whitelisted parser<br/>no negative lags"]
    X --> D["Discovery 2021<br/>panel ends 2021-12-31"]
    D -->|"|t| ≥ 2, fixes direction"| V["Validation 2022<br/>same sign, |t| ≥ 2"]
    V --> C["Deduplication<br/>|corr| < 0.7 vs every<br/>earlier holdout candidate"]
    C --> H["Holdout vault 2023<br/>one look per candidate<br/>budget per study"]
    H -->|"same sign, |t| ≥ 1.5"| A["Archive + report net of costs<br/>cash / beta / alpha"]
    H --- L[("Append only ledger<br/>in the run directory")]
    D -. "discovery t and pass/fail only" .-> P
    E[["MANIFEST<br/>SHA-256 of every rule module<br/>(all but the proposer)"]] -. checked before every run .- D
```

| Guard | What it prevents | Where |
| --- | --- | --- |
| SHA-256 hash of every file that enforces a rule (config, scoring, gate calls, splits, holdout vault, parser, data panel, loop, proposer interface, the check itself), verified when the harness is built and again before every run, before the proposer is called | Quietly loosening a threshold, moving a split date, dropping a sign check, or editing scoring code; a harness built before a change refuses to run even after a rehash | `guard.py`, `MANIFEST` |
| Each split sees a panel with read only arrays and a read only field mapping that ends on the split's last day; labels that would cross the boundary are purged | Lookahead from later periods, including through forward return labels | `splits.py`, `data.py`, `evaluator/core.py` |
| Proposals are taken as text and parsed from a whitelist; negative lags cannot be constructed | Writing lookahead into a factor; executing code or objects returned by a proposer (code in the proposer module itself is not isolated, see Limitations) | `expr.py`, `harness.py` |
| Direction is fixed at discovery; validation and holdout must agree in sign | Factors that only look good because the gate uses absolute values | `evaluator/core.py` |
| Holdout vault: every look is written to an append only ledger file in the run directory before scoring, and read back before each look; one look per candidate fingerprint (expressions that rank stocks the same way share one), a fixed budget per study; edited lines or a ledger written under other rules are refused | Repeated peeking at the holdout year until something passes, including from a new harness or a new process | `splits.py` |
| Deduplication: near duplicates (mean absolute rank correlation of 0.7 or more) of any earlier holdout candidate in the study are rejected; the holdout budget is the backstop for diluted variants that slip under 0.7 | Retrying small variants of an idea that already failed the holdout | `harness.py` |
| The proposer receives only each candidate's discovery t statistic and whether it passed discovery; validation, deduplication and holdout results are never passed back | The search steering itself toward what happened to pass validation or the holdout year | `interface.py`, `harness.py` |
| Information coefficients sampled every 5 days so forward returns do not overlap | Overstated t statistics from overlapping labels | `evaluator/core.py` |
| Long only backtest net of 5 bps per side, then a CAPM split into cash, beta and alpha | Calling market exposure or cash yield "alpha"; ignoring turnover | `evaluator/portfolio.py` |
| Trial counts come from the trial log and holdout counts from the ledger; text that does not parse and exact repeats within a run are dropped before scoring and not counted | Counters kept by hand drifting away from what actually ran | `harness.py` |

## What the demo shows

`python -m factor_harness` runs 64 trials on a simulated market with 200 stocks. The generator plants
one real signal (`flow`), one signal whose sign flips in the holdout year (`regime`), a noisy reading of
each stock's beta, and four noise fields. With the default seeds:

- The planted signal is accepted, and its holdout portfolio shows a positive residual return with a
  t statistic above 2 after costs, in a year when the simulated market fell.
- `delta(flow, 10)`, a 10 day change in the same field, also passes the information coefficient
  gates, but its residual return after costs is not significant, so it is not reported as alpha.
- Both `regime` candidates that reached the holdout were rejected for a sign flip. A third variant was
  blocked as a near duplicate before it could take another look.
- Three noise expressions passed discovery by chance and were rejected at validation.
- Negative controls on the 2021 – 2022 window: a basket of high beta stocks earns a large raw return
  in a rising simulated market, but its alpha t statistic is negative; holding 75% cash raises the ratio
  of mean to volatility of raw returns while the Sharpe ratio on excess returns stays the same.

The default data seed (`3`) was chosen because its research window is a rising market, which makes the
beta control easy to see. It is also one of the seeds where the planted signal looks best, so here is
the spread. Across data seeds 0 to 11 (`python -m factor_harness --seed N`), `flow` is accepted every
time and no noise, `regime` or `beta_hint` expression is ever accepted; the tests check both properties
on all 12 seeds. But the holdout alpha t statistic of `flow` clears 2 in only 7 of the 12 seeds (1, 3, 5,
6, 7, 8, 9) and ranges from 0.85 to 4.33. One year of holdout data is too short to confirm even a
planted effect every time.

## How to run

Requires [uv](https://docs.astral.sh/uv/) (or Python 3.12 with pip).

```bash
uv sync --extra dev        # creates .venv from uv.lock
uv run python -m factor_harness
uv run pytest
```

Without uv: `python3.12 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt && .venv/bin/pip install --no-deps -e .`, then `.venv/bin/python -m factor_harness` and `.venv/bin/pytest`.

Changing any guarded file (everything in `src/factor_harness/` except `proposer.py`) makes the harness
refuse to run until `MANIFEST` is regenerated with `python -m factor_harness.guard --rehash` and
committed. That step is meant for a human reviewer, not for the proposer.

The demo writes its holdout ledger to a temporary directory, so each demo run is a new study. Pass
`--run-dir runs/demo` to keep it; running the same command again then spends no new holdout looks,
because every candidate that already looked is rejected before it reaches the vault.

## Limitations

- Synthetic data only. The planted effects are far cleaner than anything in real markets, so the
  numbers say nothing about real factor performance.
- The fingerprint detects edits to files on disk; it does not stop a process that can write to both
  the code and `MANIFEST`, and it cannot see changes made at run time. A proposer here runs in the same
  Python process, so proposer code (including a line in `proposer.py` that runs at import time) could
  patch a gate function in memory without changing any guarded file; the harness only limits what it
  accepts from a proposer to text. A real deployment should run the proposer in a separate process (as
  an LLM agent naturally is) and keep the expected hashes outside the agent's sandbox (CI, a mount the
  agent cannot write to, or a separate service).
- The holdout ledger catches edited or removed earlier lines through a hash chain, but deleting the
  whole file, or its last lines, starts the study over. Keeping a copy where the agent cannot write is
  left to the deployment. The ledger also assumes one writer at a time.
- The candidate fingerprint compares rank orders on the discovery and validation years, so it groups
  expressions that order stocks identically. Diluted variants with a lower correlation are only limited
  by the deduplication threshold and the holdout budget.
- One holdout year is short. A residual return can be real and still miss t = 2 in a single year
  after costs, which the demo shows.
- The backtest holds weights fixed between rebalances and uses a flat cost per unit of turnover; no
  market impact, borrow costs or capacity limits.
- The CAPM split uses one market factor. A real attribution should add style and sector factors and
  heteroskedasticity and autocorrelation robust standard errors.
- The LLM proposer is a stub that shows the interface. It is not called by the demo or the tests.

## Layout

```
src/factor_harness/
  data.py          synthetic panel with planted ground truth
  expr.py          expression objects and whitelisted parser
  evaluator/       config.json, core.py (labels, IC, gates), portfolio.py
  MANIFEST         SHA-256 of every guarded file (all but proposer.py)
  guard.py         integrity check and --rehash
  splits.py        split views, the holdout vault and its ledger
  interface.py     what a proposer sees (Feedback) and must return
  proposer.py      search proposer (default) and LLM proposer stub; not guarded
  harness.py       the loop and the run report
tests/             integrity, split isolation, gates, costs and attribution, end to end
docs/case_study.md methodology and lessons from the private project
```

MIT licensed.
