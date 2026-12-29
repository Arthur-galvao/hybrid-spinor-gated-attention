# Proposed R4 recovery-data intervention (not implemented or mixed)

Observed unrestricted seed601: 2/24 hidden pass despite training loss .115; all24 submit after one public test; 44 invalid commands, of which 27 malformed and 17 syntactically valid but nonexistent paths. Current training oracle has no failures or recovery, always R/W/T/S success in four turns. Low supervised loss therefore need not imply a competent closed-loop policy.

Highest-priority next data arm: inject controlled errors into **train-only** host rollouts and then use the public rule to produce corrective next commands. Do not change existing train/dev/final task sets or select examples from dev/final.
- Wrong valid edit -> public T fails -> read/repair -> test again -> submit only after passing.
- Nonexistent path -> host E:path -> re-read correct visible inventory target -> repair.
- Malformed action -> sanitized E:command -> legal retry.
- Distractor edit (known from prior R or acknowledged write) -> public tests may pass but task issue says preserve unrelated files; learn restoration before submit without exposing hidden tests/gold state.
- Retain balanced successful original traces and cap added steps/positions. Ensure no future target or hidden outcome in prefixes, no gold access by corrective policy beyond public issue/history. Avoid oracle labels on states requiring unavailable information.
- Compare same architecture, sampled training budget/processed/completion/action counts and seeds against successful-only oracle training; report matched dev closed-loop hidden pass, exact patch, invalids, repeated test/retry, steps, context exits; keep final locked. Grammar-constrained inference is separate factorial arm, not mixed into training.

This is a proposed intervention only. Generate and independently audit a new dataset manifest and exact train provenance before any training mix or model update.
