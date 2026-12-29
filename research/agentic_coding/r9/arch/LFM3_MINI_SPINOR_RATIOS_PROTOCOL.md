# Corrected LFM mini tri-cycle + native Spinor representation ratios

This is a replacement hypothesis, not a relabeling of prior conv-only rounds. It preserves causal short convolution, sliding gated attention, another convolution, and global gated attention. Each decoder layer includes sandwich RMSNorm and SwiGLU; the tiny shell is the independently implemented official-pattern cycle, not the entire 24-layer LFM3-1.7B. It uses tied input/output weights and local window16 for tiny context64; the official local window is256. No pretrained weights. The original Hybrid source at pinned `4380e39a1a0fb084e73ba3581a5e90a83f515098` implements three **independently learned** S² residual transformations followed by GatedTALA/GQA and MoE, repeated by a shared depth loop. We retain the representation-transform motif, not its full loop/MoE/TALA, and preserve native short field dynamics (we do not treat Spinor as a memory replacement).

## Locked architecture contrasts (source-only; no fitting in this stage)

Use the independently reviewed simple language data/optimizer/protocol, before code or final data. Include the existing `lfm3_mini_trihybrid` (249856 parameters, D64 FFN231) and `lfm3_mini_spinor` (249936, D64 FFN220, one native insertion) when comparing those architectural changes. Five new variants each have 250096 parameters, D64 and per-layer FFN198. All use identical initialization for seed901 (digest `837b1a38961c1715a1ba570ab32b22a4edaad5a076a7a9b28d3cc8df0f03717a`). Their three native module weights are independent, but each module is reused across cycles or lanes. Shared scales start at .5; all trainable. A cycle is three successive `h += scale_i * spin_i(h)` updates inserted after the sliding-attention layer and before second convolution and global-attention layer.

| Variant | Serial cycles | Lanes | Total stage executions per sample |
|---|---:|---:|---:|
| lfm3_mini_spinor_3to1 | 1 | 1 | 3 |
| lfm3_mini_spinor_6to1 | 2 | 1 | 6 |
| lfm3_mini_spinor_9to1 | 3 | 1 | 9 |
| lfm3_mini_h_mean | 1 | 3 | 9 |
| lfm3_mini_h_consensus | 1 | 3 | 9 |

Here ratios mean executed Spinor stages per **entire four-layer mini tri-cycle**, not per individual LFM3 layer. The three parallel lanes are fixed 0/+120/-120 pairwise coordinate rotation frames, each executing exactly the same three-module cycle; inverse-transform incremental deltas then merge. Uniform mean vs fixed-temperature .25 cosine agreement share weights, inputs, branch count, and graph except fusion. Agreement is not reasoning correctness/confidence; wrong majority can suppress a correct minority. Frames are rotations, not mutually orthogonal vectors. They create distinct rotated inputs but do not guarantee different useful outputs. Compare serial9 vs parallel9 only as equal stage invocations, not same hardware compute shape or depth. No exact full-model speed claim.

## Counts and pre-fit checks

At D64 K13, one native transformation has `10DK+11K+D = 8527` trainable parameters. Three plus 3 learned scales =25584. LFM counts 55104/48800/55104/48800; tied embedding/head 16640 and final norm64. Sum250096. Each native stage's linear projections cost `10DK=8320` forward MAC/token, plus local convolution `9K=117`, dense causal EMA reference roughly `3KT` MAC/token for full kernel convolution, elementwise LLG/norm, and backward not counted. At T64 these terms alone are about10933 MAC/token/stage. The LFM shell and head are identical among all five, but the same costs per executed stage/sample do not imply wall-clock equality; batch folding changes shapes. Comparison to pure/single LFM modifies FFN width to keep total capacity approximately fixed, so not equal shell allocation or equal FLOPs.

Pre-fit tests: exact params/initializer/RNG across all five, distinct module pointers, counted calls and batch shape, explicit lane oracle, permutation and cyclic pre-LFM equivariance, finite all live tensor gradients, prefix/future/batch isolation and synthetic lag32/64/128 sensitivity. All4 tests passed locally with CPU Torch2.7.1. On a fixed synthetic T160 sequence, changing one token at lag32/64/128 produced final-logit max absolute delta .0154–.0396 across variants. This confirms distant influence exists at initial weights, not learned correctness. Diagnostic T160 is not train/test data and does not change frozen basic-language context64.

A reviewer and a separate exact task/data/optimizer gate must precede any actual fitting. Do not access final data. No raw sample, learned checkpoint, or private activations should be published. Report ordinary language loss, target/semantic performance separately and actual counts, and remain explicit about exploratory single seed. Do not promote on parameter counts or synthetic nonzero influence alone.

## Source pins

- `lfm3_mini_spinor_ratios.py`: 4e164ccdb0572fbe8bb00fe87bf19e0842d4216adb1704c72f1763461ee9e911
- `test_lfm3_mini_spinor_ratios.py`: abb89e12c83acc7e70a37264051d9a8b28a02d41ade8e7fe4ce1caa2aebe61f7
- `lfm3_mini.py`: 632a461bd461409cb910bc55db9d452dcf6d8f2580b6c4cd99b2f24b81a1aef5
- `lfm_h_parallel.py`: dddff48363b1b540edbffb1be90beaf2b74d98ebfeaba7753b3f91bcb1af44b4
- `lfm3_reference.py`: b7a088897865325575c1d5f4077620cd7dec9d3b00add7736a504cf34ec5f23c
- `lfm_spinor.py`: 40093a79a9592a97051b2b664ba64b756ba1f4c926b4bd210cf6070389e41d5b
- `delta_spinor.py`: b902f1f108b1a837984299778b48672cecd03ac374333f0316ced5c438c4707b

Source: original Hybrid pinned above and official LiquidAI LFM3-1.7B config at revision `f72dfe953f534820b0cbbbff63b003fd2d43ced5`. This is architectural inspiration, not an official implementation or a novelty claim.
