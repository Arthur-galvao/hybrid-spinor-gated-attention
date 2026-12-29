# R7 actual matched neural context diagnostic — seed701

Both fixed 300-step arms completed. The longer supplied visible prefix improves restricted action macro recall in this one-seed diagnostic. It does not demonstrate unrestricted generation, command execution, or real coding-agent success.

## Exact controls and post-audit

Source SHA d199ab7777e9a7891a75fd99a4de71694605ec0a023f77e54f859f6fdcea11cf; both independent marker/source/data hashes verified at start and terminal (source_data_rechecked=true). The matched repository/call ID overlap, labels, identical 249681 parameter model initialization digest dd0176c5ff0a5cb37fe29687e3815d6357b51ea7639c6841b0c3e1a7544b96c5, seed701, 300 steps B8, optimizer/schedule, train-only balanced sampler exactly match. 2400 action labels, 480 per class, 1426 distinct sampled train examples; all three checkpoint example-choice digests match, terminal e33bce95929f302b17fe30d095d0358466ad4c32c4b3f592b6b7591d3e54af68. Context-specific input digests and position budgets independently pinned. The dev set is the same837 matched records. One extra T512 train record excluded. Only visible prefix bytes supplied; actual last prompt position gathered before five-class restricted CE. No full-vocab CE, code/argument loss, generation, command execution, patch evaluation or final split access.

## Actual terminal results (equal examples/updates/parameters)

| Metric | T256 | T512 | Difference |
|---|---:|---:|---:|
| Restricted action macro |32.012%|42.606%|+10.594pp|
| Restricted action raw |33.931% (284/837)|40.382% (338/837)|+6.451pp|
| Non-read minority correct |98/380 (25.79%)|127/380 (33.42%)|+29 (+7.63pp)|
| Restricted 5-class CE |1.45385|1.27790|−12.10%|

| Dev action recall | T256 | T512 |
|---|---:|---:|
| R (457) |186/457 40.70%|211/457 46.17%|
| W (161) |37/161 22.98%|63/161 39.13%|
| T (56) |10/56 17.86%|13/56 23.21%|
| S (34) |18/34 52.94%|30/34 88.24%|
| O (129) |33/129 25.58%|21/129 16.28%|

Four of five class recall rates improve; O drops. Majority comparator raw54.60%, macro20%. Prior fixed balanced TFIDF context diagnostic, matched data but distinct feature/model recipe, yields T256 macro30.52%/raw34.65%, T512 macro45.72%/raw42.53%. Neural improvement direction agrees with the classical context probe, but T512 classical absolute score is higher. The neural scores use an action-only balanced restricted-class objective, **not** the earlier R2/R5 full-vocabulary completion objective; do not directly compare those scores as if architecture alone changed.

### Compute and coverage

| Budget | T256 | T512 |
|---|---:|---:|
| Processed positions incl dynamic right padding |465600|1080000|
| Visible prefix positions |457108|1058628|
| Padding |8492|21372|
| 6×params×positions coarse proxy |697508841600|1617932880000|
| Actual training duration, shared CPU |81.56s|241.28s|

T512 consumes 2.32× processed positions and different quadratic attention compute, so **not iso-FLOPs**. Times descriptive, no hardware acceleration/VRAM claim. One seed, same dev data with related trajectories, no independent confidence interval.

## Decision

The longer visible context delivers +10.59pp macro recall in this controlled equal-example/parameter action-only diagnostic. It supports the hypothesis that compact context information loss contributes to action collapse, but context length and input compute both change; more effective prompt packing or compressive state may help preserve useful past events within a smaller token budget. Prior classical approach gives a stronger current T512 reference. Next step: preregister a matched-position context-packing comparison that preserves prior assistant commands/test-state rather than blindly extending prefix, and replicate on independent seeds and an untouched evaluation source before any end-to-end architecture or scaling claim. No official SWE evaluation or final split used.

Aggregate terminal reports and summary retained. No raw prompt/target/IDs, checkpoint weights, per-step loss/timing traces, local approval files or model-generated commands should be published.

## Reproduction and publication layout

Exact reviewed trainer, test and dry count/digest pins are copied byte-for-byte into the R7 bench folder (relative to the R7 folder: bench/train_context_action.py, bench/test_train_context_action.py, bench/sampler_dry.json). No code packaging patch is needed: sibling r1/r2 layout is detected. The original real train/dev arrays and independently reviewed local approval markers must be regenerated/available in the authorized environment; the approval files are intentionally not shipped. Use the pinned source and local approval, then execute one CPU-thread arm at a time with --context 256 and --context 512. The plot script accepts --summary and --out to render from aggregate summary. Published terminal exports omit training/checkpoint traces, per-step timing/loss data, raw samples, model weights, approval files and local paths; configuration/source/data/approval digests are retained for provenance.
