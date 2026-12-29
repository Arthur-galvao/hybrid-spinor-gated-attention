# LFM-H pure: three latent paths × three shared native Spinor stages → one LFM-conv decoder

**Source verified and independently architecture-approved; no task fit in this lane.** User requested parallel 9:1 alternative with a best-agreed merge. This is a deterministic differentiable latent residual mechanism, not quantum computation, multiple independent reasoners, answer voting or confidence estimation.

## Prior art and lineage

Pinned source: existing reviewed pure `spinor_lfm3_9to1` (LFM3 dominant K7 gated-conv decoder primitive derived independently from official HF revision f72dfe95…; not complete official checkpoint/24-layer architecture). Keep exact shared native S² layer and exact decoder/embedding/head weights.

Related primary papers: [Hyper-Connections](https://arxiv.org/abs/2409.19606) introduces multiple residual streams and learned cross-depth connectivity; [Analyzing Stream Collapse in Hyper-Connections](https://arxiv.org/abs/2606.03483) studies underused/dominant streams and symmetry breaking. Our design uses fixed frames, a single shared operator, no learned cross-stream connectivity, and one final fusion, not reproduction of HC. [Self-Consistency](https://arxiv.org/abs/2203.11171) samples and votes over output reasoning paths, distinct from same-token hidden-delta agreement here. These underscore that parallel paths/consensus are known concepts; exact composition is an empirical hypothesis, novelty unproven.

## Core design: fixed distinct latent frames and same total executed work

For even D, fixed orthogonal rotations in each adjacent channel pair: R0=I, R1=+120°, R2=−120°. Each is orthogonal with determinant+1, inverse opposite angle. For *any nonzero h*, transformed input norms equal and pairwise cosine −0.5, **not mutually orthogonal**. Distinct input frames are guaranteed; distinct inverse-transformed residual updates after optimization are not (if shared operator is equivariant or zero, collapse possible).

Let F(h)=h+s_scale·native_spinor(h), shared weights and learned scalar. For each branch j:
- u_j=R_j h
- u'_j=F(F(F(u_j)))
- δ_j=R_j^-1(u'_j−u_j), residual increment in common frame
- fuse δ at each same token and batch element; h'=h+Σ_j w_j δ_j
- one unchanged LFM3-style convolutional decoder (already mixer+FFN residual).

Fold branch axis into batch B×3, call shared spinor layer **three times** (9 executions per original sample), not 9 serial calls. No native operation mixes batch rows; branch interactions only at same-token fusion. No mutable state crossing sequences, depth or branches. Rotating only delta preserves exact skip h if updates zero. Frames use arithmetic, not trainable matrices, no extra registered weights. Both candidates retain exact source tensor layout/seed/global RNG of serial9:1. Serial9 uses sequential depth9, parallel uses three paths depth3 with fusion; equal stage execution count is not equal hardware/scheduling compute.

### Matched fusion

Deltas shape B,T,3,D. For each token:
```
u_j = normalize(δ_j, eps=1e-6)
a_j = (sum_{k != j} dot(u_j,u_k))/2
w_j = softmax(a_j/0.25)       # consensus
w_j = 1/3                     # uniform control
```
Both compute same branch tensors and similarity; only weights differ. FP32 similarity and weighted sum; output cast back to delta dtype. Zero/equal deltas imply uniform weights; no division by unguarded norm. Differentiable consensus. Score on residual deltas not raw states because shared h dominates raw cosine. Permutation-equivariant weights and permutation-invariant fusion with corresponding branch order. Fixed temperature (no post-dev tuning).

**Wrong-majority counterexample:** δ=(u,u,-u), nonzero unit u. Scores=(0,0,-1) → weights≈(.49546,.49546,.00907), fused≈0.98185u vs uniform 1/3u. If minority −u is correct, agreement suppresses correct path. Therefore never treat weight as correctness or epistemic confidence. Shared weights mean correlated paths rather than independent reasoning evidence.

Pre-LFM cyclic equivariance check: δ_j(R_k h)=R_k δ_(j+k mod3)(h). Since cosine/weights permutation-and-rotation compatible, both fused residuals transform equivariantly before LFM; LFM decoder is not constrained to this symmetry. The test catches frame inverse/order/axis errors.

## Parameters and adapter

| Arm | Params | D/K | LFM hidden | Executed native stage count/sample |
|---|---:|---|---:|---:|
| spinor_lfm3_9to1 (serial) | 250040 |104/21|414|9 serial |
| lfm_h_mean | 250040 |104/21|414|3 branches×3 |
| lfm_h_consensus | 250040 |104/21|414|3 branches×3 |

All registered weights trainable/live; no additional params. Same byte260 untied embedding/head. Exact seed701 initialization digest `802a813f1b5e99bc9147f84b7597ae6cd5d25bf131893529cbf640851b7b2cf4`; seed401 `2ae0631a07e76a3406519fdd14bc3eaef5de3147a033b75ba973d5c89b40553e`; all 3 arms equal at given seed.

`lfm_h_parallel.py` SHA256 `dddff48363b1b540edbffb1be90beaf2b74d98ebfeaba7753b3f91bcb1af44b4`; exact deps `lfm_spinor.py`40093a79…1d5b, `lfm3_reference.py`b7a08889…f23c, pinned base via `delta_spinor.py`b902f1f…. API `build_model(name,vocab_size=260,target_params=250000,max_seq_len=256)`. Reusable `ParallelSpinorLFMUnit(d,hidden_dim,mode='consensus',kind='conv')` has same state keys/count as `SpinorLFMUnit(d,9,hidden_dim)`, direct residual output; NNT topology adaptation separate, no fit before pure benchmark/protocol. Exact config/source/test/feasibility hashes and init digests in manifest `lfm_h_manifest.json` SHA `b849325461e672f18676e382cfe2cd7d74a9cc2f546c79afe6f7fcf79be4b18c`.

## Compute and fresh-process B8 feasibility

Same dominant native Spinor stage-count shape as serial9:1 (previous packed analytic forward shape 473477020800 floating ops ignoring LLG nonlinear/cross/actual kernels), one LFM block. Extra fixed frame/inverse operations 4 non-identity rotations ×3D scalar ops per position, plus 3D subtract, cosine/norm/softmax/weighted sum O(D×3²), no additional long-range token mixer. Batched independent branch shape B×3 ×depth3 vs B×depth9, different dependency depth and activations; no exact compute/latency/VRAM equivalence or speedup. Native EMA source still length-T convolution, whole model not linear-time.

Fresh process synthetic no-optimizer action/full-vocab backward, CPU6 one thread, random tokens only, scripts `probe_lfm_h_fresh.py` fb2594…aa83 and `lfm_h_fresh_probe.jsonl` e7ba84…8ec8. All 6 finite:
| Arm | B8 T128 peak CPU RSS MiB | B8 T194 peak CPU RSS MiB |
|---|---:|---:|
| serial9 |355.04|391.50|
| mean |356.67|389.29|
| consensus |359.63|393.19|

These are process RSS with model initialization, not optimizer/actual full training peak or GPU VRAM. One-pass times variable under concurrent shared host; do not infer throughput.

## Tests and aggregate diagnostics

Independent reviewer approved architecture only; `test_lfm_h_parallel.py` SHA e51baa1807f553768d22a79e5762a74ab4c5f6eeb0c67ed56573b2f673bc3144, 7/7 CPU synthetic checks: exact init/RNG/params and folded hook shapes, orthogonal frames/inverse/norm/distinction, permutation/zero/equal/nearzero and wrong-majority counterexample, independent branch execution and cross-batch variation, actual nonzero divergent deltas, pre-LFM cyclic equivariance, causal future perturb/right pad/truncated prefix/state reset and all live finite gradients, reusable NNT D32/40 cell shape/count.

Aggregate-only `diagnostic(h,valid_mask=None)` optional caller-supplied real-token bool mask; no raw tensors returned, no retained cross-forward state. Report residual cosine and raw-state cosine, energy-normalized spread, normalized fusion deviation from mean, max weight/entropy/effective lanes, per-lane RMS energy and mean weights, tie-adjusted lane selection, zero-energy position count. Synthetic seed701 masked20 tokens: residual mean cosine0.1841, raw-state cosine0.8320; normalized spread0.5436; fusion deviation0.0637; max weight0.3795; entropy1.0893; effective lanes2.9463; start weights roughly 0.332/0.333/0.335, zero-energy count0. Branch outputs distinct at init, not evidence persistent diversity or correctness. No task data used.

## Predeclared comparison

Pure serial9 vs parallel uniform vs parallel consensus at equal 250040 and exact initial parameters. Same seed/data/objective/schedule/budget/code and hard unseen task gate. Uniform controls parallel-frame topology; consensus versus uniform isolates agreement weighting; serial vs mean compares depth allocation and frames jointly, not individual cause. If mean/consensus beats serial but consensus fails to beat mean, reject agreement as source of gain. If consensus improves task quality vs mean and serial, require replication with fixed recipe and examine collapse or wrong-majority telemetry; no selection from final, no confidence claim. Do not widen/scale or train NNT consensus variants before approved pure screen and parent scope. Actual paired fits by common benchmark only after independent per-task review; architecture-only GO is not fit authorization.
