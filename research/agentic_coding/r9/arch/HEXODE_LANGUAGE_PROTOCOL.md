# HexODE-inspired causal language pilot and merged H follow-up

## Traceable source and hypothesis

Original reference: [evaccorp/HexODE README](https://github.com/evaccorp/HexODE/blob/e62e94ab0b183ff630d902e62c436748659ec076/README.md), blob `fc1acdff2ebc8ea21fe16a69e19aeec8ef9d5a7a`; [monograph, Strip 7](https://github.com/evaccorp/HexODE/blob/e62e94ab0b183ff630d902e62c436748659ec076/paper/hex_chiral_pde_complete_monograph.tex#L1312-L1319), blob `fc389007c66df17434bdcd56ecdacaa832551848`. The source reports that a two-stage board-state model performed poorly when initializing the local stage from the previous global-stage state, and improved when separate stage states were retained. Its formal block-lower-triangular map keeps the local state independent of previous global state and lets the global stage see updated local state. This source's board-game findings do **not** establish language quality, transferable contraction, or claimed speed. We import no HexODE code, weights, geometry, board solver, quantization, MCTS, PDE, or board data. This is a small language hypothesis inspired by the separation of state subspaces.

## Core matched pair (source and task gates required)

`hexode_local_global_separate` versus `hexode_local_global_overwrite` both have D64, FFN198, vocab260, tied embedding/head, exactly250096 parameters; same exact initialized state tensors and RNG as corrected LFM ratio3 (seed912 digest `30fd90aa44c7ce3afe008ed3bb8a166dee108e5901cc53f00770574726c33f8f`). Three independently learned native S² transforms execute once on the embedding. `u=bound(Spinor3(emb(x)))`, where `bound(z)=z/sqrt(1+mean(z²))` over features at each token. Set A=B=u freshly for each sequence. Exactly2 depth passes, with independent local and global operators shared over passes:

- Let q=A in separate or q=B in overwrite.
- A_next = 0.5 q + 0.5 bound(SWA(Conv((q+u)/2)))
- B_next = 0.5 B + 0.5 bound(GQA(Conv((B+A_next)/2)))
- Read final B through RMSNorm and tied head.

Both operators use full LFM3-inspired sandwich-RMSNorm/SwiGLU decoder layers; local SWA window16; global attention causal. In exact finite real arithmetic, initial u and updated A/B have per-token RMS at most1 by the convexity of norm. This is not a global Jacobian norm bound, contraction theorem, actual convergence proof, floating-point guarantee for arbitrary values, or warm-state caching. Both stages use only prior depth states within one causal sequence, not other sequences or future tokens. First update is exactly equal because A=B=u; second distinguishes routing. Both use identical layer shapes/counts: three native transforms once; two calls each of four LFM layers. The overwrite control still uses both stages, all parameters and global attention. The only arm difference is which previous state initializes local update. No same-compute claim relative to old alternatives or equal clock.

Four independent source tests include exact initialization and counts, identical first update, differing second update, triangular local state independence from perturbing B, bounded finite states, exact calls, future/prefix/batch invariance, long-lag sensitivity and finite/live gradients. Fresh synthetic B8/T64 CPU F+B checks: separate337.11MiB, overwrite337.24MiB peak RSS; no optimizer or training. Descriptive shared-CPU elapsed310/328ms, not performance ranking. Blind architecture reviewer approved.

## User-directed merged H pair

`hexode_h_serial9` vs `hexode_h_consensus` reuse the exact same initialized core model and the separate A/B routing. Change only the native representation stage:

- Serial: execute all three independently learned native module types in order, repeat the cycle3 times.
- H: make three fixed rotated coordinate frames (0,+120,-120), execute the same three-module cycle once in each lane (fold lanes into batch), inverse-rotate incremental residuals and combine by per-token pairwise cosine-agreement softmax, temperature.25. Add combined residual to original hidden before RMS bound.

Both use exactly nine Spinor stage executions per sample, all other learned tensors unchanged, same downstream two A/B depth updates. Parallel depth and batch dimensions differ, so this is a bundle of route + consensus versus serial9, not an isolated consensus/mean comparison. Mean is a synthetic-only diagnostic toggle, no third fit. Fixed rotations/shared weights make distinct transformed inputs but do not ensure diverse outputs, distinct useful latent hypotheses, independent reasoning, specialization, or correctness. Similar vectors can be confidently wrong.

Four source tests passed: exact shared/core initialization, exact downstream A/B step equality for same inputs, call count and lane shapes, nonzero synthetic residual diversity and mean-vs-consensus difference, causal/prefix/batch/long-lag finite outputs, all gradients live. Fresh synthetic B8/T64 F+B RSS346.88/347.30MiB; elapsed532/331ms shared CPU descriptive only. Initial aggregate synthetic512 positions, consensus mean pair cosine0.131, normalized residual spread0.579, effective lanes2.837, top weight0.422, deviation from mean0.115, zero energy0. These are geometry diagnostics only.

## Falsifiable specialization follow-up (not authorized to fit in this round)

The user hypothesizes deliberately divergent useful latent alternatives followed by convergence. A later one-factor trial can add a small, fixed preregistered positive-cosine penalty `lambda * mean_{i!=j} max(cos(delta_i,delta_j),0)^2` on nonpadding nonzero same-token residual vectors to the ordinary full-vocabulary LM CE, versus identical lambda0 control. Keep branch graph/weights/seed/data/compute budget matched; measure held-out NLL, next-word scores and collapse/energy balance/diversity. Increased spread alone is not a success: random orthogonal noise could minimize the penalty and harm language. Penalty strength and eligibility masks must be preregistered, multiple seeds or held-out controls if promising. No current claim of neurodivergent thinking, parallel reasoning, or JEPA; none was run. Current frozen pairs are not altered.

## Fit boundaries

Use the established independently reviewed TinyStories ASCII-byte seed912, 1200 steps, B8/T64, exact 614400 positions per arm, same sampler and optimizer; compare matched pairs on dev BPC, accuracy and fixed unrestricted next-word aggregate. Do not modify sampled draws or access final. Do not combine scores across datasets or publish raw stories, generated completions, learned states, or checkpoints. No scaling based on synthetic tests alone. Architecture approval does not authorize task fitting by itself; exact per-arm source/data/run gate required. Merged pair after core, CPU/memory scheduling by benchmark lead.

## Exact source pins

- `hexode_local_global.py`: a9f04653dca6a7fc2f978b63a2bf1b0dbc3b9f184e72071cf52b5f87c5a8f493
- `test_hexode_local_global.py`: 578265d6bdace51f1fb4f710b1a24f49875df010fa97ce13525fafd5550a0d59
- `hexode_spinor_h.py`: 39709bdf6ec1c7a1f64360ffcd468a822f5c41e7f879dd610da29682b2c2542c
- `test_hexode_spinor_h.py`: ebb7b71a4b27d9e16ea6120ee5799d59172fddc737a12ef336a90ead6d3fa4c7
- transitive `lfm3_mini_spinor_ratios.py`: 4e164ccdb0572fbe8bb00fe87bf19e0842d4216adb1704c72f1763461ee9e911
- `lfm3_mini.py`: 632a461bd461409cb910bc55db9d452dcf6d8f2580b6c4cd99b2f24b81a1aef5
- `lfm_h_parallel.py`: dddff48363b1b540edbffb1be90beaf2b74d98ebfeaba7753b3f91bcb1af44b4
- `lfm3_reference.py`: b7a088897865325575c1d5f4077620cd7dec9d3b00add7736a504cf34ec5f23c
- `lfm_spinor.py`: 40093a79a9592a97051b2b664ba64b756ba1f4c926b4bd210cf6070389e41d5b
- `delta_spinor.py`: b902f1f108b1a837984299778b48672cecd03ac374333f0316ced5c438c4707b
