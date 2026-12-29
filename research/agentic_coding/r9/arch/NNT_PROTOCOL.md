# NNT / Jester tiny architecture lane (pretraining gate)

## Identity and canonical baseline

NNT is **not** an inferred external acronym. The user's pinned [Hybrid Spinor upstream, `nns_blocks.py`](https://github.com/Arthur-galvao/hybrid-spinor-gated-attention/blob/4380e39a1a0fb084e73ba3581a5e90a83f515098/nns_blocks.py) explicitly names the `nnt_stack` and `nnt_grid4` architectures: independent-weight neural blocks with a causal S² Spinor layer and SwiGLU; stack is serial, grid is parallel with per-position block-to-block Mars message passing and softmax readout. The [prior Community Memo audit](https://github.com/Arthur-galvao/hybrid-spinor-gated-attention/blob/045d4a5a1ac602574b060272fac8ce5244d130ea/research/agentic_coding/r1/memo/notes.md) explicitly lists NNT_stack as a comparator. No unsupported expansion of acronym is required. Original `nns_blocks.py` SHA256 `9709da8af260108f147d88c57a55590d5f948334d06ef9a4d953acecce0474b2`; local copy differs only in package-relative import. Pinned `hybrid_attention_benchmark.py` SHA256 `1806fc6b5e37dfd32d75ccf1a8031aafe68a70d0acc712e485f4496262fdf23c` is unchanged. Only the model definitions are called; no dataset or benchmark execution from upstream module. No third-party downloaded code is executed.

| Variant | Parameters (unique trainable) | D | Blocks | K | FFN width |
|---|---:|---:|---:|---:|---:|
| nnt_stack |249,956|80|4|8|149|
| nnt_grid4|249,821|80|4|8|139|
| nnt_extrema|250,116|80|4|24 scalar channels|136|
| nnt_mean_control|250,116|80|4|24 scalar channels|136|

All byte vocab 260, untied embedding/head, two full causal GQA at pre/coda, no persistent cross-example state. NNT stack/grid are a **topology bundle** contrast (different FFN width and Mars params), not capacity-isolated. Their S² reference EMA is length-L depthwise convolution (quadratic work), so no linear-time NNT claim. Grid communication is same-position only, not lookahead. Jester pair uses exact same state-dict initial values at fixed seed, parameter count and all common components. The sole implementation distinction is causal pooling reduction. Cross-family comparisons are parameter/token matched but not iso-FLOPs. No speed or VRAM extrapolation.

## Jester hypotheses

See the separate frozen [JESTER.md](JESTER.md) idea log for three unconventional mechanisms, mathematical updates, predictions, matched controls, falsifiers, and explicit pending empirical status.

## Recovery and gate

Restored code arrays are the exact prior public HF corpus [`PiotrSty/code-search-net-mit`](https://huggingface.co/datasets/PiotrSty/code-search-net-mit/tree/e7b053345de5afdd7999699ba040ebf65f77ef9f) using original fixed five rowgroups (0,25,62,100,124) / 12,111,538 range bytes, train/val hashes `1cd06ebf2da6b7d8c9551fcac0c5f4d7d54b7341d60db13ae07bfef427ebac8e` / `cc38e2ddf22e05d823b0a3c44b6236e1a911df7c6f8f03419dff2827c9bc39b3`, 2,524,213/464,056 tokens. R3 T128 train/dev regenerated only, 6000/800 and 440203/58727 tokens, NPY hashes `4293cab2ca006951cd558e66a581306176e9ecb8b9deed99cac4ecbd2d10cdc0` / `259f7a8d062c20941001a24066233a19f034d832d09095427fd354fd7709a860` match prior aggregate. No final created or read. Raw arrays/attribution remain local; do not publish copied records. License/benchmark limitations reiterated in original data card. Common training and hard unseen semantic tiers owned by benchmark lane, not this source note. Require independent model and benchmark review before training. No scale promotion until user sees all ~250k screening results and decides.

Run `OMP_NUM_THREADS=1 python -m unittest -v test_nnt_models.py` with CPU torch; adapter takes `build_model(name,260,250000,max_seq_len)`, forwards `[B,T]` token IDs to `[B,T,260]` logits. Tests verify causal prefix (same shape and different-length), random preceding call resets, finite logits, all learned parameters have nonzero finite gradient, independent blocks have distinct storage, exact extrema/mean initialization. Model tests are engineering checks, not learned skill results.
