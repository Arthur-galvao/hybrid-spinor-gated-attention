# R3 actual fixed-budget scaling diagnostic: 250k → 500k → 1M

**Completed three actual CPU training runs, not meta-only.** Same inspected Transformer loop_gated family and masked completion/action objective, seed401, 600 steps each. No final item read or action executed; no weights/raw outputs published. This isolates model-size changes within a single architecture, not compute-normalized scaling and not evidence of optimal architecture.

Approved trainer SHA `2f3e7b94ac0a1a2848742eccc5028fb16eb5e743c6650f22253e49a7d9d6c968`. All config fields other than target/model_config/param count match. Same byte vocabulary260, T128×B8, alternating 1:1 code/workflow, AdamW, schedule, fixed dev decode subset of 24. Same independent exact training-sample/mask chain at every trace, final `2de7a6b982a5c24189d177c8fc4d3790a517342f2e6ea0a9d1911bafd561386b`. CPU7, one thread; concurrent usage means measured time is descriptive only.

| Actual counts common to all scales | Value |
|---|---:|
| Training steps | 600 |
| Processed positions incl pads | 614400 |
| Code supervised | 307200 |
| Workflow valid | 173605 |
| Workflow completion incl EOS | 23970 |
| Workflow action terms | 2400 |
| Workflow padding | 133595 |
| Unique supervised positions | 331170 |
| Additional overlapping auxiliary action terms | 2400 |
| Workflow records sampled (with replacement) | 2400 |

## Development quality at planned terminal step600

| Metric | 249,681 params | 499,185 params | 1,001,121 params |
|---|---:|---:|---:|
| D / expert width | 80 / 61 | 112 / 98 | 160 / 145 |
| Action constrained/unrestricted | 596/800 (74.50%) | 596/800 (74.50%) | **650/800 (81.25%)** |
| Completion NLL | 0.418572 | 0.395039 | **0.335217** |
| Action NLL | 0.516302 | 0.465570 | **0.374296** |
| Code dev NLL | 2.324947 | 2.163940 | **2.055174** |
| Greedy grammar | 22/24 | 24/24 | 24/24 |
| Greedy action | 17/24 | 20/24 | 19/24 |
| Greedy path | 6/24 | 8/24 | **9/24** |
| Greedy revision | 16/19 | 15/19 | 16/19 |
| Greedy value | 0/6 | **2/6** | 1/6 |
| Greedy joint args | 3/24 | **5/24** | 4/24 |
| Greedy full exact | 3/24 | **5/24** | 4/24 |
| CPU process peak RSS (MiB) | 421.31 | 454.11 | 537.97 |
| 6N×processed-position proxy (not actual FLOPs) | 920424038400 | 1840195584000 | 3690532454400 |

At 1M vs250k action rises +6.75 percentage points, completion NLL falls approximately19.9%, action NLL27.5%, code NLL11.6%. At 500k terminal action is unchanged but completion/action/code CE improve and two more greedy exact outputs succeed. At 1M greedy exact drops one relative to 500k; argument correctness is not monotonic and the decode sample is tiny. Strong latest-relevant baseline remains action89.5%, exact84.75% across dev; matched greedy-subset baseline22/24 action,21/24 exact. **None of the models approaches heuristic full-command accuracy.**

No per-problem paired contingency available in aggregate-only reports; one seed and n=24 decode are insufficient for robust leader claims. Same processed positions does not equal same compute; wider/deeper matmul shapes raise actual compute. The 6N proxy excludes repeated recurrent execution costs, sequence-length attention, optimizer, etc. CPU process RSS is not inference or training GPU VRAM; train times128.27/188.50/348.68s exclude dev and are not comparable under shared resource contention.

### Action learning curve

| Step | 250k | 500k | 1M |
|---:|---:|---:|---:|
| 100 | 32.75% | 42.50% | 43.125% |
| 200 | 51.875% | 54.25% | 65.875% |
| 300 | 65.00% | 71.125% | 67.75% |
| 400 | 69.375% | 77.25% | 77.25% |
| 500 | 72.00% | 77.75% | 77.875% |
| 600 | 74.50% | 74.50% | 81.25% |

All comparisons use the preselected terminal checkpoint, not a cherry-picked earlier peak.

### Per-motif action counts

| Motif | n | 250k | 500k | 1M |
|---|---:|---:|---:|---:|
| base | 108 | 87 | 83 | 88 |
| missing | 140 | 106 | 109 | 109 |
| overwrite | 129 | 90 | 92 | 100 |
| stale | 137 | 103 | 100 | 100 |
| testfail | 104 | 65 | 71 | 103 |
| transient | 44 | 42 | 35 | 44 |
| writefail | 138 | 103 | 106 | 106 |

1M's largest gains in test failure and overwrite motifs are encouraging, but stale and missing remain weak, and improved first-action type does not prove complete argument generation.

## Scaling conclusions and stop condition

Actual training reached 1,001,121 parameters. Capacity helps byte code NLL and action selection; exact command generation remains unresolved and nonmonotonic. Do not extrapolate this into a 250M model plan or claim optimal architecture. Lower-tier candidates need more seeds, larger fixed dev generation subset, and appropriate task/compute controls before selecting model and budget. 250M needs actual hardware feasibility, data and training budget evaluation; meta construction previously only checked shapes/counts.

Local aggregate reports and hashes (not weights):

- 250k: `results-workflow-600-s401/workflow_r3-code1_workflow1-completion_action-transformer-250000-T128-s401/report.json`, SHA `50f69bd9d61236d1cd24b5b9e5ba7a8ecf0f3ea30c1ab55788fcab79944c116b`
- 500k: `results-workflow-600-scale-s401/workflow_r3-code1_workflow1-completion_action-transformer-500000-T128-s401/report.json`, SHA `cc755e58f4d821cf846e37ac2f096e9c2b7cafed51a88fd6e1368ec913c9f42a`
- 1M: `results-workflow-600-scale-s401/workflow_r3-code1_workflow1-completion_action-transformer-1000000-T128-s401/report.json`, SHA `64d8e01ff38d4538262116001d7934a6712df7e382448eaa051630282673e307`
