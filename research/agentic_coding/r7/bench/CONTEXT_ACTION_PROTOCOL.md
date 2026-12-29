# R7 matched neural visible-context diagnostic — protocol fixed before results

**Question:** Does supplying the existing longer visible prefix (T512 rather than T256) improve next-action classification under a fixed action-focused neural recipe? Prior independent matched-context TFIDF diagnostic finds balanced macro30.52%→45.72%, raw34.65%→42.53%, with much more prior assistant-command visibility. That is a reason to test, not evidence that neural agents repair code better.

## Data and experiment

- Same independently reviewed public compact SWE-at-Scale trajectory proxy, original marker and exact T256/T512 train/dev source hashes pinned. Match exact (trajectory_id, call_id) separately by split; verify repository and class labels. T256/T512 raw train3348/3349, common3348 (drop one T512-only entry); dev837/837, exact common837. No official final/test dataset, no ground truth patch/command execution, no raw text or record IDs exported.
- Use only BOS and visible prompt UTF-8 bytes. Strip all completion text and repository metadata after alignment. Ground truth action enum supplies **classification label only**. Five-class CE restricted to R/W/T/S/O logits at each true last visible prefix position; no full-vocabulary/next-byte, code, argument CE or generation task. The causal LM still computes vocabulary logits internally but score only these five classes. Aggregate per-class and macro/raw restricted action accuracy, minority action counts, CE, confusion counts. This is **not** an unrestricted action-generation or agentic coding benchmark.
- Same loop-gated Transformer249681 params, seed701, identical initial tensor SHA256 dd0176c5ff0a5cb37fe29687e3815d6357b51ea7639c6841b0c3e1a7544b96c5, same AdamW lr0.003, betas(.9,.95), wd.01, clipped norm1, 300 steps cosine schedule B8, all action-only, no code mix. CPU2 one thread, sequential. Fixed evaluations at100/200/300 and compare terminal only; no dev tuning.
- Train-only class-balanced sampler: shuffle all five classes in each 5-draw block; uniformly select with replacement within each aligned train class pool. Exact 2400 labels/480 each, 1426 unique of3348 train records, identical example order and class draws both contexts. Dev original class imbalance (R457,W161,T56,S34,O129) remains; majority raw54.60%, macro20%. Prior all_scrub TFIDF comparison is contextual evidence, different model/feature recipe, not architecture parity.
- Both arms use dynamic right pad to longest actual visible prefix per batch, gather at each true last byte; model causal prefix invariance tested. T256/T512 are source context budgets, not padding lengths. No hidden current action text or completion fed into model. T512 necessarily processes more positions/attention compute; this is equal examples/updates/labels/parameters, **not equal positions/FLOPs** or a pure information-isolated experiment at iso-compute.

## Dry sampler and model pins (not training results)

| | T256 | T512 |
|---|---:|---:|
| Aligned train / dev |3348 / 837|3348 / 837|
| Updates / action labels |300 / 2400|300 / 2400|
| Unique sampled train |1426|1426|
| Visible prefix positions |457108|1058628|
| Processed positions incl pad |465600|1080000|
| Padding positions |8492|21372|
| Params × positions ×6 (coarse proxy) |697508841600|1617932880000|

Shared train example selection digest e33bce95929f302b17fe30d095d0358466ad4c32c4b3f592b6b7591d3e54af68; context-specific input digests T256 a5bd15c39c8659d2fa5299606db43ba149e99b18049a2063b524f2db15283459, T512 35e0ce5621f15323b891cb188c0e1042e04e68150e2d6a1fda298c4a2cca135c. Exact intermediate pins in sampler_dry.json. Proxy excludes quadratic attention, routing/backward details and optimizer, not measured FLOPs. Train times shared-host descriptive only.

Original source/data reviewer marker and new local independent review marker required before aligned loader/training. Exact source/data hashes and deterministic prefixes rechecked terminal; resumable checkpoints retain local state only. Source/test/dry digest approved before actual runs; no protected final set, raw text or weights published.

## Decision rule

Compare terminal macro/individual minority actions and restricted CE at equal examples/update/params. If T512 raises macro and actual minority recalls, it supports visible context as a bottleneck under this action-only recipe. If not, longer prefix alone is insufficient. Neither direction reveals unrestricted output correctness or command execution quality. Any measured improvement needs replication and a separate end-to-end coding evaluation before claims or scaling.
