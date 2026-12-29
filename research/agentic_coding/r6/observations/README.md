# First actual compact-kernel copy comparison, seed401
Exact same 249122 params and bitwise initial tensors as R5 dense copy, same 600/T128/B8/one-to-one schedule, sample digest2de7…386b, processed614400, supervised331170+2400 aux, reviewed source/data. Strict causal gate passed, dev-only 800 actions/24 greedy.

| Metric | R5 dense copy | R6 positive-kernel copy |
|---|---:|---:|
| Code NLL | 2.340847 | 2.326862 |
| Action correct | 627/800 | 658/800 |
| Completion NLL | .102166 | .172780 |
| Exact command | 19/24 | 14/24 |
| Grammar | 24/24 | 16/24 |
| Path | 22/24 | 15/24 |
| Revision | 18/19 | 12/19 |
| Value | 4/6 | 0/6 |

Reject as quality replacement at this budget. Better action/short code loss does not compensate grounding drop, which is central. Fixed pointer state8KiB per sequence rank8 theoretical; current reference training chunk history2MiB at B8/chunk32 vs one dense score0.5MiB at T128, no measured end-to-end speed/VRAM. No scramble/run or retuning, later compact long-context work needs new evidence. Known positive-kernel attention, not novel; no actual SWE/final.
