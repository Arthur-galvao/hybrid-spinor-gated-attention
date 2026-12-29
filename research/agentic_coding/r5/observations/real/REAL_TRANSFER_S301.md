# R5 real-trajectory transfer, seed301

**Actual copy and scrambled 300-step runs completed, and prior vanilla checkpoint diagnostic verified. No transfer of a useful identity-copy effect at this budget.** Real data are the frozen independently reviewed SWE-at-Scale compact trajectory proxy, repository-disjoint train/dev, clipped prior context and next shell argument text. This is not an official SWE benchmark, free generation, execution, repair success or a novel architecture claim.

## Fixed recipe and audit

One CPU thread, T256 B4, rank8 generator, seed301, fresh 300-step cosine schedule, code/real 3:1, completion CE plus unweighted full-vocabulary action CE. Same source/data hashes as original vanilla R2 and prior data reviewer marker. Copy and scrambled have identical initial seeded tensors and 249122 trainable parameters; vanilla 249681 (secondary approximate iso-parameter comparison); identity-vs-scrambled isolates symbol mapping at equal capacity. Exact final counts 307200 processed positions,230400 code-supervised,70510 real-valid,14579 completion,300 action,6290 padding. 244979 unique supervised positions +300 auxiliary loss terms. 282 distinct of3348 real train records (8.42%). Copy/scrambled sampled tensors exactly match, final SHA256 chain `02141c39eabe5ce8b5cdd1b2b3c6d093a9383f44cfdcd947f331efed6729ecf7`. Original vanilla checkpoint loaded with weights_only=True, source/config/data/counts and all previous code/dev metrics re-confirmed within absolute1e-9 before argument diagnostic. No raw commands, generated text, checkpoint weights, final data, or local approval markers published.

## Terminal teacher-forced dev metrics (837 records)

| Metric | Vanilla loop-gated Transformer | Pointer copy | Pointer scrambled |
|---|---:|---:|---:|
| Params |249681|249122|249122|
| Code dev NLL |2.58564|**2.54965**|2.55846|
| All token NLL |3.22566|3.27390|**3.19071**|
| Completion CE |2.19697|2.23678|**2.18857**|
| Action CE |**1.33631**|1.34992|1.34494|
| Constrained/unrestricted action |457/837 (54.60%)|457/837|457/837|
| Action macro |20.0%|20.0%|20.0%|
| Minority action (non-read) |0/380|0/380|0/380|
| Clipped argument byte CE |2.43525|2.42692|**2.38844**|
| Argument byte top1 |12785/33087 (38.64%)|12972/33087 (39.21%)|**13259/33087 (40.07%)**|

All three predict read for every development action. Counts: R457, O129, W161, T56, S34; majority baseline54.60%, macro20%. Argument mask covers 33087 bytes across837 real dev records; bytes after `action:bash:` up to LF/EOS, teacher forced, not executable command correctness.

Copy has slightly lower code and argument CE than vanilla, but higher completion/action CE. Scrambled has lower completion and argument CE than copy (argument delta +0.03848 copy minus scramble; copy has 287 fewer correctly predicted argument bytes). Identity mechanism therefore did not demonstrate transfer against its matched control. No promotion; the single seed is descriptive. Shared CPU contention prohibits speed inference.

## Proposed next fixed-budget diagnostic (not run)

Test all three arms from fresh initialization with the same T256 B4, seed301, 3:1 mix, objective and 1200-update cosine schedule; score at fixed 300/600/900/1200 and compare terminal only. Four times the positions; 1,228,800 processed,921600 code-supervised,280799 real-valid,58070 real-completion,1200 action,26401 padding. Unique supervised979670 +1200 auxiliary action terms; 1014 distinct sampled real records of3348 (30.29%) versus282/3348 at300. Fixed reconstructed final stream digest `3efe40922bcaf1d6b3177472d1ba246270533dbfd1490cf163abf1f5695e919d`; original data and both prior review markers required, plus new independent long-budget source review. No new hyperparameter tuning, no final, no execution. It tests whether current negative outcome was undertraining, not whether copy works at production scale. If copy does not beat scrambled on argument CE and minority action stays at zero, deprioritize identity-copy for real work. This is planned source only; review and campaign authorization required before actual training.

Reports: `results-pointer-real-s301/real-completion_action-transformer_pointer-{copy,scrambled}-250000-s301/report.json`, `results-pointer-real-s301/vanilla_argument_diagnostic.json`. Longer trainer: `train_pointer_real_long.py`; tests reconstruct exact sampler/digest/count budget without training.
