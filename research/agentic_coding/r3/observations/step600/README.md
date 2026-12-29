# Six-hundred-step architecture contrast (exploratory seed401)
Same completion+action objective, T128 B8, fixed alternating code1/workflow1, 600 steps (different learning-rate schedule from 300-step experiment, not continued checkpoint), 614,400 processed positions. Every paired sampler digest matches independent reconstruction; code307,200, valid workflow173,605, completion23,970, first action2,400, unique supervised331,170 +2,400 aux. Two architectures at ~250k, exact budgets/model-specific params logged.

| Dev metric | Transformer | Base spinor |
|---|---:|---:|
| Unrestricted action | 596/800 (74.50%) | 609/800 (76.125%) |
| Code NLL | 2.32495 | 2.24386 |
| Completion NLL | 0.41857 | 0.49556 |
| Grammar validity | 22/24 | 22/24 |
| Complete command | 3/24 | 3/24 |
| Correct path | 6/24 | 5/24 |
| Revision | 16/19 | 15/19 |
| Value where applicable | 0/6 | 0/6 |

Base spinor slightly better action/codemodel NLL, worse completion NLL and argument grounding, exact tied. Both far below strong cheap heuristic 89.5% dev action/84.75% exact and matched 21/24 exact. The Transformer longer schedule improved over its own shorter run (67.75→74.5 action, exact0→3) but not close to solve. Single seed, mixed outcome, no clear architecture winner. 500k Transformer diagnostic is next to study scaling, not a promotion or proof of optimum. Concurrent CPU times not controlled. Final data untouched.
