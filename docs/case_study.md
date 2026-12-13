# Case study: keeping an autonomous factor search honest

This note describes a private research project and what it taught me. The project code, data and
logs stay private because the market data is licensed. Every number below was recomputed from the
project's own state files and git history unless it is marked otherwise. Nothing here is a claim of
trading performance.

## Context and my role

From February to July 2026 I built a factor research system on Microsoft Qlib for a US large cap
equity universe. I designed the framework, the evaluation rules and the state files, and I later led
the audits described below. LLM coding agents (Claude Code, run locally and in scheduled cloud
sessions) executed the search loop and much of the later analysis. I did not check every
output the agents produced by hand, which is exactly why the evaluation layer mattered.

The structure follows Karpathy's autoresearch loop:

| File | Who changes it | Role |
| --- | --- | --- |
| `prepare.py` | nobody during a run | data loading, universe filter, label, scoring |
| `train.py` | the agent, five variables only | the candidate factor expression and its tags |
| `program.md` | me | the protocol: gates, search strategy, what the agent may not do |

## How a candidate was scored

- Universe: index members with price of at least $5 and 20 day average dollar volume of at least $1M.
- Each day, the factor is winsorized at the 1st and 99th percentiles and standardized across stocks.
- Score: daily Spearman rank correlation (IC) with the 5 day forward return, measured open to open
  from the day after the signal. ICIR is the mean IC divided by its standard deviation.
- Gates: discovery year 2021, |ICIR| ≥ 0.05; validation year 2022, |ICIR| ≥ 0.08 and positive IC on at
  least half the days; correlation below 0.70 against the five strongest archived factors; holdout
  year 2023, same sign as validation and |ICIR| ≥ 0.06, checked in batches after every 10 new
  population entries.
- State: a population of candidates that passed validation, an archive of those that passed the
  holdout, and an append only graveyard of failures with the stage and reason.

The harness's trial counter reached **4,622** between March 18 and April 13, 2026. The first 1,657
trials ran on a local machine; most of the rest ran in scheduled cloud sessions of 20 trials each.
Agents tagged candidates into 19 signal families. The final archive holds 476 factors from 17 families.

## What went wrong and what it taught

**1. A rule that lives only in the instructions is a suggestion.** The protocol said a factor needed
a holdout ICIR with the same sign as validation and |ICIR| ≥ 0.06 to enter the archive, but no code checked it, and the agent appended rows by hand.
When the rule was finally enforced, **197 of 670 archived factors (29%) failed: 194 because the sign of
the relationship flipped between validation and holdout, 3 because the holdout magnitude fell below
the threshold.** The fix was a schema validator that rejects any archive row violating the gate
whenever the archive is loaded.

**2. A data fix without an invariant does not stay fixed.** Six days earlier, a cleanup had already
removed 144 sign inconsistent factors. A merge from the cloud branch, which still had the old rows,
brought 123 of them back within three days. Only the code level check made the cleanup stick.

**3. Absolute value gates hide unstable signs.** Discovery and validation used |ICIR|, so a factor could
predict in one direction in 2021 and the other in 2022 and still pass. Sign agreement was checked
only at the holdout.

**4. A holdout that is consulted constantly stops being a holdout.** The holdout year was scored for
every surviving candidate, and archived factors (selected partly on their holdout result) were fed
back to the agent as parents for new proposals. That lets holdout information leak into the search.
The genuinely unseen period was the later strategy backtest window, and it was in turn reused across
many strategy variants.

**5. Deduplication was too narrow.** New candidates were compared only with the five strongest archived
factors, and the correlation window included the holdout year. The final archive of 476 rows contains
449 distinct expressions.

**6. "Immutable" was a convention, not a control.** No cloud agent session edited the evaluation
module. It did change in two local commits during the search window: a March 19 refactor that added
windowed scoring and the correlation check, and a one line performance setting on March 24. The
history cannot show whether a person or a local agent made those commits. In one cloud session the
agent edited the fixed part of the runner script, hard coding a single expression into the scoring
call; the next session reverted it. No hash check or file permission was in place to catch it.

**7. Counters kept by hand drift.** The trial counter says 4,622, the per family counters sum to 5,102,
and only about 2,850 trial IDs have a record anywhere in the state files' history. Counts should be
derived from an append only log, not maintained alongside it.

**8. Lookahead can hide in the data pipeline, not just in expressions.** A later audit found that
insider trading and short interest fields had been aligned to trade or report dates without the
filing delay. The pull code was fixed, but 39 archived factors that use those fields were never
scored again, because the data refresh was blocked. They should be treated as suspect.

**9. Check what a performance number is made of.** (From the project's own reports and saved
result files, not rerun for this note.) The best strategy variant held most of its capital
in cash. Its headline ratio was computed as mean over volatility of total returns, so the cash yield
inflated it; on returns in excess of the risk free rate it was much lower. The underlying factors
mostly captured market, style and sector exposure. One model trained on factor neutral labels showed
an alpha t statistic of 2.51, but across ten training seeds the mean t statistic was about 0 (only one
of ten above 2), and making the portfolio sector neutral brought the estimated alpha to about zero. Deflated Sharpe ratio,
probability of backtest overfitting and Hansen's SPA tests, run by the agents on the strategy library,
did not support statistically significant alpha. I stopped treating the project as an alpha search
and started treating it as a research platform whose main output is reliable negative results.

## What I would keep

- A small editable surface for the agent and a fixed scorer. Agents are productive inside a narrow
  interface and drift outside it.
- Population, archive and an append only graveyard, so failed ideas are kept with their reasons.
- Separate time windows for discovery, validation and holdout, a shared universe filter, a registry
  of filing delays per data source, and schema validation of every state file.

## What the public prototype changes

| Problem in the original | Prototype behaviour |
| --- | --- |
| Gates enforced by the agent reading logs | Gates are code; the run report is derived from the trial log |
| Evaluator protected only by instructions | SHA-256 hash of every module that enforces a rule (evaluator, gates, splits, holdout vault, parser, loop), checked when the harness is built and before every run; only the proposer is outside it. It detects edits on disk; it does not isolate proposer code running in the same process |
| Absolute value gates | Direction fixed at discovery; validation and holdout must agree |
| Holdout scored for everything, results fed back | One look per candidate and a budget per study, recorded in an append only ledger file that every new harness reads; the proposer sees only discovery t statistics and whether each candidate passed discovery |
| Correlation against the top five, holdout year included | Correlation against every earlier holdout candidate, discovery and validation years only |
| Overlapping 5 day labels in the IC statistics | IC sampled every 5 days so label windows do not overlap |
| No cost or turnover in the factor gates | Holdout report includes a backtest net of costs and turnover |
| Ratios on total returns | Sharpe ratio on excess returns, plus a cash, beta and alpha split |

## Status

The private project has been paused since July 2026. Its market data ends in March 2026, and a
refresh was blocked by data access, so no results cover any period after March 2026.
