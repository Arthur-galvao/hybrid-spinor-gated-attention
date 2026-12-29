# R9 — Delta-rule memory × pinned Spinor

## Evidence and scope

- Original [Hybrid Spinor repo, pinned 4380e39](https://github.com/Arthur-galvao/hybrid-spinor-gated-attention/blob/4380e39a1a0fb084e73ba3581a5e90a83f515098/README.md): the published tiny model combines three Spinor slots with one gated attention slot and recurrent depth. The R2 source already replaces global TALA with scalar gated-delta versus additive memory, so this sweep must not relabel that established experiment as a new architecture.
- [Community Memo architecture map, pinned 9225bd7](https://github.com/Arthur-galvao/community-memo/blob/9225bd7d8e1158157f05592549c9398cd3837f56/Mapas/arquiteturas.md) lists the DeltaNet, Gated DeltaNet, KDA and GDN2 progression, and identifies hybrid comparisons under comparable budgets as a study gap. The memo is a literature index, not independent empirical proof.
- [DeltaNet / Yang et al., NeurIPS 2024](https://arxiv.org/abs/2406.06484) uses error-correcting fast-weight updates and a parallel chunkwise algorithm. [Gated DeltaNet / Yang et al., ICLR 2025](https://arxiv.org/abs/2412.06464) combines adaptive decay with the delta update. [Gated DeltaNet-2 (2026)](https://arxiv.org/abs/2605.22791) separates channel-specific key-side erase and value-side write. The [official NVlabs implementation](https://github.com/NVlabs/GatedDeltaNet-2) and [FLA GDN2 layer](https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/gdn2.py) specify this recurrence. [Official FLA GDN layer](https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/gated_deltanet.py) includes short convolutions and optimized chunk/recurrent kernels; neither is reproduced here. No downloaded third-party implementation executed.
- Published [1.3B GatedDeltaNet HF config, pinned 501ea31](https://huggingface.co/m-a-p/1.3B-100B-GatedDeltaNet-pure/blob/501ea31031a37eff708bb0614f36031e9142ce35/config.json) uses width 2048, 24 layers, eight heads of 256, L2 Q/K normalization, short convolution size four, untied embeddings and chunk mode. [Official Qwen3-Next config](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/config.json) has a full-attention interval of four, 16 linear key and 32 linear value heads of width 128, 48 layers. These real configurations substantiate the hybrid literature, not the quality or scale of our tiny reference.

## Hypothesis and matched controls

GDN2-inspired channel-wise erase and write could mitigate interference between stale and current compressed observations in a fixed-state memory, even after Spinor's local features. The published recurrence is known; its use in this tiny Spinor-local hybrid is an experimental applicability hypothesis, not a novelty claim.

Use the exact pinned R2 local Spinor shell: d=80, 16 spin channels, three gated Spinor slots, one memory slot, two depth loops, W32 pre/post GQA (dense SDPA masks), width-96 four-expert FFN, untied byte V260 LM head. All three variants have 249,789 trainable parameters and identical initialized tensors for a fixed seed.

State orientation is M[V,K]. At each step, form P=M multiplied channelwise by alpha on its key axis. Let u=P(erase⊙k); update M=P+(write⊙v−u)kᵀ and read Mq. This is the transpose of the published GDN2 recurrence. Keys/queries L2 normalized; gates sigmoid. Initial decay half-lives are (16, 64, 256, 1024) tokens by head, e/w=.5 (fixed before seeing dev). Gates learn freely. No uniform contraction guarantee for arbitrary channel erase, since the effective erase matrix need not be symmetric; unit tests only bound tested cases.

- `spinor_gdn2_decoupled`: channel-wise erase, write and decay.
- `spinor_gdn2_tied`: same per-channel logits produced; average erase/write logits into one shared scalar beta per head, preserving all registered/trainable parameters and equal initial outputs. Channel decay remains, so this control is KDA-style, not the full scalar GDN architecture. Effective gate degrees differ intentionally.
- `spinor_gdn2_additive`: same tied write-beta; erase zero. All projection parameters remain trainable through the combined beta. Not necessary to run all arms if the matched tied contrast fails initial screen.

Each full memory call initializes its state. A terminal state may only be passed explicitly for a contiguous token chunk of the same invocation; do **not** pass the old final-sequence matrix into the next depth loop, which would leak future context. No hidden dataset label, tool output, or future input as supervision.

## Explicit compute / memory

Memory projections total 35,840 MAC/token/memory invocation (Q/K/V/decay/erase/write/out-gate/output, biases omitted). Layer has **36,144** trainable parameters including norm and biases: d+(4d+2)H(K+V). Each reference recurrence invocation uses 2,672 scalar multiplications and 1,840 additions/subtractions per token (four V×K matrix-element products plus gate products; reductions use K−1 terms), excluding norm, nonlinearities, gate reductions and output gating. Two loops reuse params but execute two memory invocations. This is not full-model FLOPs or iso-FLOP evidence.

FP32 matrix state per invocation/sequence = 4×H×V×K = **2,560 bytes**; B8 = 20,480 bytes. Sequential transparent scan is O(T H V K), autograd storage grows in T, and full model has dense pre/post SDPA despite W32 mask. Spinor states and depth-loop/cache behavior are not included in the matrix-state estimate. No fused kernel, cache implementation, speedup, or actual GPU/VRAM claim.

## Reproducibility

Source SHA-256: `b902f1f108b1a837984299778b48672cecd03ac374333f0316ced5c438c4707b`  
Tests SHA-256: `8ffc359a7fd3f4f70fce13e4cab0ae630527b2534f9d3e3a7407616af8f40be9`

Four synthetic test groups passed: explicit matrix oracle, erase/write independent behavior, chunk continuation and reset, finite gradient and matching parameter/init, arbitrary future perturbations, padded/truncated prefix causal agreement. Tests use no raw corpus, holdout or generated tool execution. No training yet. Screening uses the common exact R8-packed real-action protocol and matched seed/count/digest; only prespecified aggregate dev metrics, no final.
