# Actual 250k → 500k → 1M Transformer scaling diagnostic
Same seed401, objective completion+action, 600 steps B8/T128 fixed1:1 code/workflow, exact same raw sampler digest and all counts, no final, target is the only model-build intervention. Actual parameters include vocabulary/head. All 614,400 processed positions; compute is **not matched**.

| Metric | 249,681 | 499,185 | 1,001,121 |
|---|---:|---:|---:|
| Code NLL | 2.324947 | 2.163940 | 2.055174 |
| Completion NLL | 0.418572 | 0.395039 | 0.335217 |
| Action NLL | 0.516302 | 0.46557 | 0.374296 |
| Unrestricted action | 596/800 (74.50%) | 596/800 (74.50%) | 650/800 (81.25%) |
| Exact command | 3/24 | 5/24 | 4/24 |
| Grammar | 22/24 | 24/24 | 24/24 |
| Path | 6/24 | 8/24 | 9/24 |
| Revision | 16/19 | 15/19 | 16/19 |
| Value | 0/6 | 2/6 | 1/6 |
| Joint arguments | 3/24 | 5/24 | 4/24 |

Better code/response NLL and 1M action, but not monotonic exact commands; still below strong heuristic 89.5% all-dev action and matched 21/24 exact. One seed, 24 decoded cases, no winner. CPU shared, training elapsed ~128/189/349s; process RSS ~421/454/538MiB, not GPU memory proof. 6N positions is only a rough dense proxy, not true looped FLOPs.

## 250M feasibility at current resources
Meta-only 10 architecture counts in r5/scale (no allocated weights/train). 250M FP32 weights+grad+2 Adam moments >=3.725GiB before activations/optimizer intermediates. A crude parameter-linear projection from observed 1M CPU 348.7s for 614,400 positions gives about 24 hours merely for the same tiny 614,400-position budget at 250M, or about 22 years for 5 billion positions (20 per parameter), assuming unchanged effective training compute throughput. This is not a hardware benchmark; BLAS size, recurrent loops, target architecture and GPU acceleration change the relation. Current CPU cloud is unsuitable for meaningful 250M training. A short 250M smoke also would not prove skill. Real 250M effort requires verified hardware, memory profiling, tokenization/core scaling studies, larger permissive corpus, measured 5–25M intermediate steps and compute budget. Preserve user workflow and budget, no paid compute assumed. 
