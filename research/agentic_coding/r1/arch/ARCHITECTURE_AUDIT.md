# Hybrid Spinor R1 architecture audit

## Pinned baseline and scope

Upstream: [Arthur-galvao/hybrid-spinor-gated-attention@4380e39](https://github.com/Arthur-galvao/hybrid-spinor-gated-attention/tree/4380e39a1a0fb084e73ba3581a5e90a83f515098). The three files in `upstream/` were retrieved via the GitHub connector; their Git object IDs matched the independent clone.

| File | Git blob |
|---|---|
| hybrid_attention_benchmark.py | 3c8ccf49e5c3fcdbd6a4ff47c7259b412d9f6f13 |
| nns.py | bed7cca528c7356321a404a236de9e4d5da8a091 |
| nns_v3.py | f09a83c5c3ac6e441b2785d38ecc0376f605eb8c |

Frozen `models.py` SHA256: `84c2d32e0614b5a3fe64223e8fbe9718d78103d673692d7b8332bc306c494891`.

No upstream runtime or user branches were changed. All R1 runs should distinguish candidate quality from implementation smoke tests.

## What the upstream results actually support

The later 250k-param consolidated report states (mean across 3 seeds):
- MQAR calibrated (16 pairs/9 gaps): spin_gated4 71.01%, ordinary loop 52.04%, loop_gated 38.78%.
- Maze distance 16: base_v2 67.93%, spin_gated4 66.82%; close competing architectures.
- WikiText-2 character LM at 8192 steps: loop_gated 2.1248 ± 0.0012 BPC versus spin_gated4 2.1346 ± 0.0072; no language-modeling win for gated spinor. All were still improving.
- Existing report already warns throughput is confounded by differing TF32 settings, models iso-parameter but not iso-FLOP, and three unused parameters in cells models. R1 uses a single CPU FP32 recipe and reports actual elapsed time/throughput separately from quality.

The earlier README's 13.3× number is **analytic KV+state capacity**, not measured peak GPU VRAM, not training VRAM, and not later V3 results. In `UnifiedLoopedModel.kv_state_kb`, L=4096, R=4, D=80, 4 query heads, 2 KV heads, fp16:
- Looped core: 2 attention blocks × 4 recurrences × 2 (K,V) × 2 KV heads × 20 head dims × 4096 × 2 bytes = 5,120 KiB.
- TALA core: (16 shared base + 4 × 8 stage) × 4096 × 2 bytes + assumed 3 ×16×3×2-byte spin state = 384.28125 KiB.
- Ratio ≈13.32×, but subsequent V2/V3 add full GQA prelude and coda, each a theoretical 640 KiB. Adding these alone yields 6,400 / 1,664.28125 ≈3.85× (R=4). At the V3 LM R=2, 3,840 / 1,536.28125 ≈2.50× under the same relaxed accounting.
- Even these revised ratios are only conditional arithmetic. The cited implementation has no incremental generation-cache API; it runs full-sequence SDPA, materializes per-token state B×T×K×C×3, and uses a length-T depthwise convolution for EMA. It omits spinor temporal history per executed layer/loop, activation memory, weights, optimizer state and allocator workspace. No claim of actual exact streaming decode or total VRAM reduction is warranted.
- The GatedGQA/TALA code computes rope_dim=max(2,(head_dim//4)*2), corresponding to 10 of 20 dimensions (50%) at D80, despite prose saying 25%; preserve code for exact comparisons.
- Experts.forward computes all 4 experts then zero-weights the non-top2 outputs. Total parameters are counted, but no sparse-dispatch FLOP/speedup claim is warranted.

## Variants; ROI hypotheses (not outcomes)

| R1 name | Change at 250k | Reason | Main uncertainty |
|---|---|---|---|
| transformer | exact upstream loop_gated | strongest existing character LM control | task/compute dependence |
| spinor | exact base_v2 TALA | separate simple spinor baseline | no cell update/selective read |
| spinor_gated | exact spin_gated4 | highest existing calibrated recall | no general LM superiority established |
| spinor_local | two pre/post full GQA modules narrowed to causal W=32; seeded weights bitwise equal to gated | preserve global TALA while testing redundancy of two outer global layers | dense mask is not faster O(TW) kernel; long-range recall may drop |
| spinor_hybrid | replace TALA by GatedGQA, remove unused base projection, width reconciled | test latent bottleneck vs recall | stronger cache/quality tradeoff unknown |
| spinor_selective | gated variant with learned input-dependent per-channel EMA retention, 3 scalar gate weights per spin layer, initialized zero | selectively retain code identifiers / tool outputs rather than fixed decay | vectorized associative scan, numerical behavior and overhead need measurement; not full delta-state SSM |
| spinor_loopfilm | learned per-loop diagonal scale and h0 injection shift, identity init, width reconciled | specialize recurrent refinement at low added complexity | quality improvement unproven, width difference disclosed |

These are separate interventions, not cumulative promotion. The local candidate retains global TALA and full-sequence forward; any actual speedup or memory saving must be measured with a streaming or appropriate fused kernel later. The scan variant is an associative selective EMA, not a claim of novel selective state/delta network.

## Budget counts (all registered parameters, untied input/output tables included)

Vocab=260. At D80 embeddings and LM head alone are 41,600 weights. Actual counts:

| Variant | Target 250k (D80) | Target 500k (D112) | Target 1M (D160) | Target 250M (D1536, meta only) |
|---|---:|---:|---:|---:|
| transformer | 249681 | 499185 | 1001121 | 249988609 |
| spinor | 249692 | 500418 | 1000500 | 250008727 |
| spinor_gated | 250325 | 500609 | 1000445 | 250006307 |
| spinor_local | 250325 | 500609 | 1000445 | 250006307 |
| spinor_hybrid | 250005 | 499377 | 999165 | 250001699 |
| spinor_selective | 250334 | 500618 | 1000454 | 250006316 |
| spinor_loopfilm | 249685 | 499713 | 999165 | 249994019 |

Gated-family source has 3 registered but unused spin_scales. The table includes them exactly as upstream. All other registered parameters participated in the smoke pass. The exact baseline MoE expert width is reconciled according to the source's iso-param formula; this is not iso-FLOP. Meta tests allocate no model weights, prove only construction/count, and do not establish useful scaling. 250M FP32 weights+gradients+two AdamW moments alone need about 4 GB decimal, before activations/temporary tensors, no GPU available. A 250M train should not be implied from meta construction; conditional GPU resources and measured lower-scale learning curves are required.

## CPU verification (PyTorch 2.7.1)

Run `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m r1.arch.test_models`.

Final results: 6/6 tests passed in 5.643 s (CPU):
1. exact seeded state-dict/logit bitwise equality independently constructed from verbatim upstream ModelV3 for all 3 baseline names;
2. causal future perturbation and truncated prefix invariance at T=64/B=2, deterministic repeated forward, finite backward gradients and nonzero new gate/FiLM gradients on every candidate;
3. all seven true counts within 0.3% of each requested 250k/500k/1M target;
4. fixed-gate selective EMA parity with original convolution T=1,17,64,129;
5. stable associative prefix scan and sequential recurrence forward and input/retention gradient parity FP64 over lengths 1,2,3,17,64,129 and 3 gate scales (18 scenarios);
6. W32 attention matches exact full attention for short contexts and final output invariant to masked prefix changes, with paired seeded exact baseline weights.

Observed initial prefix logits max abs drift 9.54×10^-7 (floating point), no NaN/Inf in gradient. These are software correctness tests, not performance wins. Later training results must be held separate and use data provenance, fixed token budgets, seeds, task-specific metrics and elapsed/peak memory.
