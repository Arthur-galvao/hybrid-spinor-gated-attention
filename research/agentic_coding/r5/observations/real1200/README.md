# R5 real trajectory transfer, longer budget (seed301, 1200 updates)

**All three actual runs completed. Identity copy failed to beat its matched scrambled control at the longer budget; action collapse remained.** A real compact, repository-disjoint teacher-forced clipped trajectory proxy is not an official SWE benchmark, command execution, code repair success or a novel architecture result.

## Exact experimental controls

Reviewed long trainer SHA `9ed03779f5096e7272c880b427cb378609ba61522b87fe3099d5ce81c70058da`. Seed301, 250k target, T256 B4, CPU2 one thread, new runs from initialization with 1200-update cosine, fixed code3:real1 schedule, completion CE plus full-vocabulary action CE weight1. Vanilla249681; copy/scrambled249122 each and identical seeded initial tensors. The 300-step point shares the short run's sampled stream, **not** its LR schedule or model state.

All prior source/data/approval pins revalidated at start and terminal; three actual reports source_data_rechecked=true; post-audit all source/data/marker hashes and common configuration match. Every 300-step sampled digest/count matches across arms; final `3efe40922bcaf1d6b3177472d1ba246270533dbfd1490cf163abf1f5695e919d`. Exact per-arm budget: 1,228,800 processed positions,921600 code-supervised,280799 real-valid,58070 real-completion,1200 actions,26401 padding; 979670 unique supervised positions plus1200 auxiliary action terms. 1014/3348 distinct real training records (30.29%); short 300 run covered282/3348 (8.42%). No final split, raw examples or command generations, no executed commands. Checkpoints/review markers remain local.

## Matched terminal dev results

| Metric | Vanilla loop-gated Transformer | Pointer identity copy | Pointer scrambled |
|---|---:|---:|---:|
| Params |249681|249122|249122|
| Code dev NLL |2.04888|**1.94372**|1.98654|
| All token NLL |2.67933|2.72744|**2.48948**|
| Completion CE |1.30236|1.31515|**1.26395**|
| Action CE |**1.22914**|1.22992|1.23352|
| Constrained/unrestricted action |458/837 (54.719%)|457/837 (54.60%)|457/837 (54.60%)|
| Action macro |20.124%|20.0%|20.0%|
| Non-read minority correct |1/380 (0.263%)|0/380|0/380|
| Clipped argument-byte CE |1.52080|1.51551|**1.47053**|
| Argument top1 (33087 bytes) |20645 (62.40%)|20733 (62.66%)|**21391 (64.65%)**|

All 837 approved dev records' argument mask: bytes after `action:bash:` before LF/EOS, 33087 bytes. This is teacher-forced byte prediction, **not** full-command correctness. R457/O129/W161/T56/S34. Copy and scrambled predict read for all 837; vanilla gets one minority W correct and all457 R.

Copy's argument CE is +0.04498 compared to scrambled, and it predicts 658 fewer argument bytes correctly (~1.99 percentage points); copy's completion CE is +0.05119. Code NLL is lower for identity copy, but there is no useful action or argument transfer against the matched symbol-identity control. These results reproduce the short-budget negative identity-copy direction while byte prediction substantially improves in all arms.

### Short 300 → long 1200 terminal comparison (different cosine schedules)

| Arm | Completion CE | Argument CE | Argument top1 | Minority correct |
|---|---:|---:|---:|---:|
| Vanilla |2.1970 → 1.3024|2.4353 → 1.5208|38.64% → 62.40%|0 → 1|
| Copy |2.2368 → 1.3151|2.4269 → 1.5155|39.21% → 62.66%|0 → 0|
| Scrambled |2.1886 → 1.2640|2.3884 → 1.4705|40.07% → 64.65%|0 → 0|

Compute: observed training261.2s/246.3s/249.0s on shared host, descriptive only; equal positions and approximate iso-parameter not exact iso-FLOPs. No speed guarantee or GPU inference. Three arms at the same seed are not three independent seeds.

**Decision:** deprioritize the plain identity-copy mechanism for real next-action/argument transfer. Longer budget helped predict text but did not solve minority action collapse. The real-trajectory label/context signal, imbalance/partial observability and supervision strategy merit separate controlled experiments before expensive scaling. No final claim, no 250M promotion.

Published aggregate-only terminal reports: `vanilla-s301.json`, `copy-s301.json`, `scrambled-s301.json`; matched aggregate audit `matched_summary.json`. No checkpoint traces, per-step timings or losses, raw commands, dataset records, model weights or local reviewer approval files are included. Provenance digests identify sources/inputs and reviewed local markers, not their contents. The comparison graph uses short and long terminal aggregates only.
