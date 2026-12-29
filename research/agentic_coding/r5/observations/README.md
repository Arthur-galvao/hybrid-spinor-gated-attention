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
