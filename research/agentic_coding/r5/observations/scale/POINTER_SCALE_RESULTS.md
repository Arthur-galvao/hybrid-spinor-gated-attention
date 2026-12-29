# R5 actual pointer-copy scale ladder, seed401

**Completed actual 500k and 1M trials, both exit0.** Independent reviewer approved frozen scale trainer and 250k seed402 replication before launch. Same CPU protocol 600 steps/T128/B8/1:1 code-workflow, same source/target tensors; all runs compare on fixed 800 workflow dev teacher-forced examples and 24 stratified greedy dev cases. Dev set reused across sizes/seeds, synthetic state-machine benchmark, not independent evidence or end-to-end software engineering. No final read or weights publication. No timing/throughput claim from concurrently loaded CPU.

## Scale-matched quality
All values at final step600; NLL nats per byte token lower is better. Exact/grammar/path counts denominator 24. Revision denominator19 and patch-value denominator6. Action denominator800 balanced, unconstrained (=constrained here).

| Model | Actual params | Code NLL | Workflow CE | Action | Exact | Path | Rev | Value |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla 250k |249,681|2.32495|.41857|74.500%|3/24|6/24|16/19|0/6|
| Pointer 250k (R5 seed401) |249,122|2.34085|.10217|78.375%|19/24|22/24|18/19|4/6|
| Scrambled 250k matched|249,122|2.35603|.30668|79.875%|6/24|12/24|17/19|0/6|
| Vanilla 500k |499,185|2.16394|.39504|74.500%|5/24|8/24|15/19|2/6|
| **Pointer 500k** |**501,090**|**2.15211**|**.06140**|**82.625%**|**19/24**|**21/24**|**18/19**|**4/6**|
| Vanilla 1M |1,001,121|2.05517|.33522|81.250%|4/24|9/24|16/19|1/6|
| **Pointer 1M** |**1,000,002**|**2.03315**|**.08052**|**78.375%**|**19/24**|**22/24**|**18/19**|**4/6**|

- 500k: +14 exact, +13 path, +3 rev, +2 value, +8.125 pp action; workflow CE **−84.46%** and code NLL −0.55% vs vanilla.
- 1M: +15 exact, +13 path, +2 rev, +3 value; workflow CE **−75.98%**, code NLL −1.07% vs vanilla. Action **−2.875 pp** vs strong vanilla, grammar 23/24 vs24/24. Pointer copy's clear gain is argument correctness and command exactness, not uniform action policy improvement.
- Across pointer scales **exact completion remains 19/24**; 500k has lowest workflow CE and highest action accuracy, 1M best code loss, path ties 250k. Increasing width at fixed data volume/steps does not prove monotonic workflow quality or scale laws. Larger matched scrambled not run; earlier 250k two-seed copy/scramble replication supports literal-copy mechanism at 250k, not identification of causal benefit at every larger scale. Do not pool repeated dev rows as independent samples or infer significance from margins alone.

## Exact pair integrity
Every completed scale report matched pinned sample SHA chain:
`2de7a6b982a5c24189d177c8fc4d3790a517342f2e6ea0a9d1911bafd561386b`.

Identical counts: 600 steps, 300 code/300 workflow; 614,400 allocated input positions; code unique supervised 307,200; workflow valid173,605, completion23,970, action2,400, workflow padding133,595; total unique supervised331,170 plus auxiliary action2,400. Source/data and pinned baseline report rechecked unchanged after each run. Fixed position budget is not iso-FLOPs across model sizes or pointer vs vanilla; parameter counts differ slightly and pointer adds Q/K head work.

## Verified aggregate sources (publish reports only)
- R5 scale trainer SHA256 `6870110d12591a6470bc29183bc63a0d95448ac73529d5d603d1a64c7ab1016b`, pointer source `f474fdc05cc3f778dbbba16603244c58f506c0aaced7b8dd3a4555054bad6f78`.
- 500k aggregate SHA256 `a262ebe7157e17793ccab7bbe332b8e7f6432ea7a3da8162a415c7b0801e3898`; pinned vanilla `cc755e58f4d821cf846e37ac2f096e9c2b7cafed51a88fd6e1368ec913c9f42a`.
- 1M aggregate SHA256 `8f5c1cb4c00a8b17ef21e025b88cc1aa33eabb48d6988fe24be8fc4248326d94`; pinned vanilla `64d8e01ff38d4538262116001d7934a6712df7e382448eaa051630282673e307`.
- 250k aggregate SHA256: pointer `6016e2b48629b9fee13cd71ffc1a7837abfb7a49431619914912557014eb7e5e`; scrambled `752f5a774f079f5a6dc00571e4a55ec4b45a937253d845d22d5fbe0b742609dc`; vanilla `50f69bd9d61236d1cd24b5b9e5ba7a8ecf0f3ea30c1ab55788fcab79944c116b`.

**Decision:** promote exact contextual copying as a promising measured workflow argument mechanism worth testing independently on agent trajectory data and multi-step closed synthetic environment (with non-copyable distractors and generated argument cases). 500k is the current best workflow loss/action point under this budget; 1M establishes that the copy gain persists against a larger vanilla, but does not improve exact completion over smaller pointer. Before 250M real training, need a compute-aware pilot and independent evaluation at larger data volume/hardware; no current 250M training or optimality proof. No novelty claim: see literature on pointer sentinel and Copy-Paste Language Models.
