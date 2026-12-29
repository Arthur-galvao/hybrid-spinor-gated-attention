# First actual pointer-copy arm (preliminary)
Source/data/architecture reviewed and exact 614,400 processed positions / sampler digest2de7…386b match R3 600-step seed401. Pointer249122 vs vanilla249681, same d80 but reconciled FFN widths; not exact iso-FLOP/parameter comparison with vanilla. Matched same-state/count scrambled control in progress.

| Metric | Vanilla Transformer | Pointer copy |
|---|---:|---:|
| Code NLL | 2.324947 | 2.340847 |
| Completion NLL | 0.418572 | 0.102166 |
| Action NLL | 0.516302 | 0.437882 |
| Unrestricted action | 596/800 | 627/800 |
| Exact command | 3/24 | 19/24 |
| Grammar valid | 22/24 | 24/24 |
| Correct path | 6/24 | 22/24 |
| Revision | 16/19 | 18/19 |
| Value | 0/6 | 4/6 |
| Joint args | 3/24 | 19/24 |

Strong preliminary observed grounding effect, +66.67pp exact on same small greedy dev subset; no claim of actual real coding or statistical significance, no per-example pairing metadata to compute p-value. Heuristic reference still 21/24 exact and 89.5% overall dev action. Known causal pointer/copy mechanism in decoder LMs; not novelty. Need exact scrambled negative control (same pointer weights/compute but permuted copy index), fresh seeds and independent closed-loop repair results before any architectural promotion. No final data or raw generations published.

## Matched scrambled control complete
Both pointer arms 249,122 parameters, initial state bitwise paired, same exact processed/sample/eval budgets, same q/k/gate and cost shape, only source byte mapping differs. 
| Metric | Scrambled | Copy |
|---|---:|---:|
| Code NLL | 2.356032 | 2.340847 |
| Completion NLL | 0.306683 | 0.102166 |
| Action NLL | 0.380154 | 0.437882 |
| Action correct | 639/800 (79.875%) | 627/800 (78.375%) |
| Exact complete | 6/24 | **19/24** |
| Correct path | 12/24 | 22/24 |
| Revision | 17/19 | 18/19 |
| Value | 0/6 | 4/6 |
| Joint args | 6/24 | 19/24 |
| Grammar | 24/24 | 24/24 |

Copy byte identity strongly improves argument grounding vs scrambled, +13/24 exact, despite scrambled slight action advantage. Real code loss similar and copy slightly better vs scrambled. Still toy workflow dev, one seed, 24 exact cases and below matched rule heuristic21/24. No robust inference or novelty, true R4 closed loop and seed402 replication are next. Direct prior art: Copy-Paste Language Models (Godey & Artzi, Oct 2026) and earlier code/copy work, see literature.md. Disentangle identity vs geometry (base Spinor with copy compared matched scrambled) before claiming Hybrid Spinor-specific gain.

## Seed402 replication
Second complete seed, reverse run order, frozen protocol/no retuning. Independently precommitted sample digest3f99e93038c88c8ac3842f17224bcaafa69928809c7d111dc8f8195bc1024207, processed614400, code307200, workflow valid174115/completion24016/actions2400/padding133085, unique supervised331216+2400aux. Same 249122 registered params, same states and inputs within matched pair.

| Metric | Scrambled | Copy |
|---|---:|---:|
| Code NLL | 2.365057 | 2.415285 |
| Completion NLL | 0.302959 | 0.085515 |
| Action NLL | 0.404673 | 0.340443 |
| Unrestricted action | 648/800 | 657/800 |
| Exact | 12/24 | 21/24 |
| Correct path | 15/24 | 22/24 |
| Revision | 16/19 | 17/19 |
| Value | 1/6 | 4/6 |
| Joint args | 12/24 | 21/24 |
| Grammar | 24/24 | 23/24 |

Two matched seeds: exact **18/48→40/48** (same 24 dev records reused; not 48 independent tasks), path27/48→44/48, value1/12→8/12. Replicated argument grounding gain, but seed402 code NLL +2.12% and no general action advantage guaranteed. R5 seed402 copy matches strong heuristic's exact21/24 on dev; no final/SWE correctness, known pointer generator mechanism. Candidate to test larger 501090 and 1000002 parameter pointer at same budget and within other backbone; no optimal claim.

Base Spinor plus copy first seed401 actual 250093 params: code NLL2.24475, action73.75%, exact16/24, path20/24, value4/6, completion.12667; compared to prior vanilla base Spinor exact3/24. Matched scrambled Spinor still running; no claim control or superiority over Transformer copy (19/24). 

## Matched base Spinor copy/scrambled interaction (actual)
Same data/digest and 250093 parameters both, identical initial state, only byte identity map differs. Copy/scrambled exact16/24 vs3/24, path20 vs5, revision18 vs13/19, value4 vs0/6, joint17 vs3, completion CE.126671 vs.438836 (−71.13%). Action590 vs598/800 (copy slightly worse), action CE.559465 vs.499879, code NLL2.244748 vs2.225414, grammar23 vs24. Vanilla base Spinor3/24 exact. Copy identity transfers to actual base Spinor under matched controls, not evidence of superior Spinor geometry (Transformer copy19/24 exact, code NLL2.341 vs Spinor copy2.245). Known mechanism, single seed, no final/controlled timing/real SWE claim. 
