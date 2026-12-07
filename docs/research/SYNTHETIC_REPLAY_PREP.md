# Synthetic exploratory replay scaffold

This isolated preparation is not a historical experiment, a paper execution path,
or evidence of economic value. No market data loader was added.

- Each hypothetical long uses the first hourly opening reference strictly after
  the decision is available. A signal released at 04:00 cannot use the 04:00 open.
- No price is inferred for missing, duplicate or out-of-window observations.
  A missing entry, intermediate hour or terminal reference makes the round-trip
  outcome unavailable. This retrospective coverage gate is not a tradable filter;
  never treat unavailable outcomes as zero or omit them from the coverage count.
- Fit each model on chronological training rows only. Purge any training label
  reaching the evaluation boundary; purge evaluation labels reaching the end.
  Feature construction and train-only fitting remain the caller's responsibility.
- Gross and net fixed-unit P&L differ by one-way fees and combined spread/impact on
  both sides. The synthetic reference does not establish fill probability, venue
  equivalence, depth or account-specific fees.
- First exploratory sensitivity proposal: 10 bps fee, plus 15/40/90 bps
  spread-and-impact **per side**, with explicit no-fill conditions before
  portfolio-level claims. These are stress assumptions, not venue estimates.
  Keep benchmark assumptions and timestamps comparable.
- Next gate: approved partition allowlist and independent verification of data
  admission before adding any historical reader. Then run simple descriptive
  baselines and build portfolio accounting separately.

Run from the isolated worktree:
`python -B -m unittest discover -s tests/research -p 'test_p62_exploratory_replay.py' -v`
