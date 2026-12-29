# R3 objective pair seed 401 — completed pilot, development only

**Observed empirical pilot, not architecture selection.** The first 250k Transformer objective comparison on the stronger synthetic workflow benchmark completed both arms. No locked final item loaded, no command executed, no weights or raw generated strings published. R1/R2 frozen. Independently approved trainer hash `2f3e7b94ac0a1a2848742eccc5028fb16eb5e743c6650f22253e49a7d9d6c968`.

## Matched experimental design and counts

Same exact architecture (upstream loop_gated, 249,681 params), seed401, code/workflow datasets and source hashes, T128×B8, 300 steps, fixed alternating 1:1 code/workflow schedule, AdamW and optimizer/LR schedule. Both arms used CPU affinity 7 and one thread; R1/R2 concurrently running, **do not compare wall time as an efficiency conclusion**. Objective is the only intentionally changed configuration (record_lm, action-weight0 vs completion_action, action-weight1).

Independent NumPy-only replay of the deterministic sampling/masks and reviewer replay reproduced exact final digest `1ddf3da5ec08c1f1fce9f43dfb858be207227d0539987860459247f3e12ffc0e`; all intermediate digests agree across reports. Config dictionaries match except objective/action-weight; matched dev baseline subset identical.

| Count | Both arms except indicated |
|---|---:|
| Steps | 300 |
| Code / workflow steps | 150 / 150 |
| Processed positions | 307,200 |
| Code supervised positions | 153,600 |
| Workflow sampled records (with replacement) | 1,200 |
| Workflow valid positions | 85,926 |
| Workflow completion incl EOS | 11,956 |
| Workflow first action | 1,200 |
| Workflow padding | 67,674 |
| Unique supervised, record_lm | 239,526 |
| Unique supervised, completion_action | 165,556 |
| Auxiliary duplicated first-action terms, completion_action | 1,200 |

## All 800 dev records

| Metric | record_lm | completion_action |
|---|---:|---:|
| Constrained action accuracy | 323/800 (40.375%) | 542/800 (67.75%) |
| Unrestricted action accuracy | 323/800 (40.375%) | 542/800 (67.75%) |
| Completion CE incl EOS | 0.6420312 | 0.5713147 |
| Action CE full vocabulary | 1.2631843 | 0.7461980 |
| Code dev NLL | 2.5407524 | 2.5298805 |

Completion-action gains 27.375 percentage points on the first action and lowers completion CE ~11.0%, action CE ~40.9%, code NLL ~0.43% descriptively. There is one paired seed; aggregate-only reporting does not supply per-problem contingency for a paired significance test. No claim of statistically established generalization.

Cheap action baseline: balanced random 25%, latest event 43.125%, latest relevant **89.5%**; latest relevant exact completion **84.75%**. These show that even the better objective remains far below a simple strong reference. Oracle exact 100% by synthetic task definition, not a model result.

### Action learning curve

| Training step | record_lm | completion_action |
|---:|---:|---:|
| 100 | 29.5% | 37.625% |
| 200 | 39.75% | 56.375% |
| 300 | 40.375% | 67.75% |

Completion-action still improves >11 percentage points in the last interval, supporting an undertraining diagnosis rather than a settled optimum.

### Motif-level constrained/unrestricted action counts (equal in both arms)

| Motif | Dev n | record_lm | completion_action | Gain |
|---|---:|---:|---:|---:|
| base | 108 | 52 (48.15%) | 75 (69.44%) | +21.30 pp |
| missing | 140 | 73 (52.14%) | 106 (75.71%) | +23.57 pp |
| overwrite | 129 | 30 (23.26%) | 71 (55.04%) | +31.78 pp |
| stale | 137 | 57 (41.61%) | 104 (75.91%) | +34.31 pp |
| testfail | 104 | 33 (31.73%) | 58 (55.77%) | +24.04 pp |
| transient | 44 | 20 (45.45%) | 27 (61.36%) | +15.91 pp |
| writefail | 138 | 58 (42.03%) | 101 (73.19%) | +31.16 pp |

## Matched greedy subset, 24 dev cases

Fixed stratified action/motif selection, identical decode seed in both arms. Exact output includes newline; argument denominators based on expected applicable fields. This small subset is descriptive only.

| Metric | record_lm | completion_action |
|---|---:|---:|
| Grammar valid | 21/24 | 21/24 |
| Decoded action correct | 8/24 | 12/24 |
| Path correct | 3/24 | 2/24 |
| Revision correct | 9/19 | 11/19 |
| Value correct | 0/6 | 0/6 |
| Joint args | 1/24 | 0/24 |
| Full exact | 1/24 | 0/24 |

Matched subset cheap latest-event action 9/24, exact4/24; stronger latest-relevant action22/24, exact21/24. Completion-action does **not** improve full exact command here. The model can increasingly choose the type of next action but cannot reliably identify correct file, revision and patch arguments. It remains far from solving multi-step coding tasks.

## Outcome and next step

Completion-action is a *candidate training objective* for longer baseline replication because it improves action, CE and every represented motif under a matched seed. It is **not** a demonstrated better agent: full commands remain essentially unsolved. A fixed longer 600–1,000-step baseline diagnostic with the same objective (match any paired comparison's seed/context/data/optimizer; pre-register), larger greedy subset/full dev if affordable, plus more seeds before selecting architecture is warranted. Do not tune on locked final. No architecture promotion or 500k/1M scaling based solely on this pilot. No GPU experiment or novelty result.

Local aggregates: `results-workflow-objective-s401/workflow_r3-code1_workflow1-{record_lm,completion_action}-transformer-250000-T128-s401/report.json`. Checkpoints are local only, not release artifacts. Training times measured descriptively under concurrent resource usage (55.10s and61.70s excluding dev); do not present speedup.
