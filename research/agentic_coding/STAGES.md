# ROI-ranked research plan

Prioritize changes whose mechanism is identifiable and cheap to falsify, not claims of novelty.

| Priority | Hypothesis | Why / cheapest credible measurement | Stop or advance |
|---|---|---|---|
| 1 | Completion / action supervision | No new architecture; compare record-LM vs completion+action loss, identical records/padded positions. R1 stream objective can learn syntax without decision competence. | Require better unrestricted action and completion on development, not merely constrained choice; report code NLL impact. |
| 2 | Remove redundant full global outer attention | W32 local mask changes no weights; quantify loss of long-distance recall and code NLL. Dense mask itself is not an efficient kernel. | If no degradation, implement an actual windowed/incremental kernel and check parity. |
| 3 | Per-loop FiLM or input anchoring | Tiny parameter overhead, independent interventions; compare exact matched tokens and equal-time checkpoints. | Reject if lower loss is offset by large cost and no task benefit. |
| 4 | Matrix delta vs additive | Same weights/gates/count; distinguish correction from simple decay by overwrite stress and real trajectory action/command supervision. | Demand consistent improvement beyond simple baseline; sequential reference cannot claim speedup. |
| 5 | Selective EMA, latent vs GQA hybrid | Existing ablations can isolate adaptive retention and latent bottleneck; evaluate long-range state probes. | Only combine interventions after standalone evidence. |

The rule-based synthetic action policy is an oracle by construction. Even a learned 100% on that proxy does not demonstrate code repair. The real trace dev set has only 3 repositories; report macro accuracy, majority baseline, completion CE and repo/trajectory clustered uncertainty, and never execute predicted commands without a separate sandboxed evaluation protocol.

## Scale
250k pilot first, longer 250k matched training next, then 500k and 1M for finalists; retain looped Transformer and conventional Transformer controls. Use the same tokenization, split, training budget and objective. Log evaluated positions, supervised positions, learning curves and elapsed compute per seed. The R1 width-only 250M construction (D1536) is not an architecture optimum; evaluate width/depth, sharing and vocabulary choice at smaller scales first.

250M FP32 weights, gradients and two AdamW moment arrays alone cost ~4 GB decimal (3.73 GiB), before activations and temporary buffers. A rough dense approximation of 5 billion positions (20 per parameter) is 7.5e18 training FLOPs at 6ND; loops, attention, all-expert dispatch, byte tokenization and recurrence invalidate interpreting this as an actual measured FLOP count. Cloud experiment is CPU only. Report memory/compute forecast from actual 500k/1M measurements before attempting larger scale. A minimal smoke at 250M can verify construction or finite updates but not agentic coding ability. No paid compute planned.
