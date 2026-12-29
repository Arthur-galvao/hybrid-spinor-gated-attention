# Corrected mini tri-hybrid reference: one faithful layer-type cycle, not full LFM3

## Primary evidence
- LiquidAI/LFM3-1.7B official [config](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/config.json), [model source](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/modeling_lfm3.py), [configuration source](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/configuration_lfm3.py), pinned exact revision f72dfe953f534820b0cbbbff63b003fd2d43ced5. Text read only; no remote execution/weights.
- [LFM3 technical report v1](https://arxiv.org/abs/2612.00514v1), [Liquid AI launch architecture description](https://www.liquid.ai/blog/lfm3).
- Details/equations/source hashes in LFM3_REFERENCE.md. Official schedule C,C,G,[C,SWA,C,G]×5,C =13 conv/5 SWA/6 global, 24 layers, D2048/I7680, H16/KV4/head128, K7, SWA window256, full 262144 context, tied 128K embeddings, QK RMS norm, head gates, two sandwich norm residuals per layer, global zero-tail partial RoPE and SWA full RoPE. Official backbone 22T pretrained tokens; not comparable to our tiny initialization.

## Corrected experimental arms

Use one representative independently weighted cycle C,SWA,C,G (2/4 conv, 1/4 local, 1/4 global approximates type proportions). All four residual blocks retain their own operator/FFN/norms. Prior single-conv arm was primitive ablation, not a credible proxy for the complete tri-hybrid. This corrects that design gap.

- `lfm3_mini_trihybrid`: four independently weighted tiny decoder layers.
- `lfm3_mini_spinor`: identical cycle with extra residual native S² transformation after SWA, before second convolution and global GQA. h'=h+0.5*Spinor(h) at initialization, scale trained. Spinor is representation-processing, not attention replacement. It retains upstream native defaults; this is not an architectural claim of superiority.

Both use K7, local W16 for T64 first word-language pilot (official W256, intentionally scaled). Full causal attention retains all context positions, GQA H4/KV1, global partial RoPE half frequencies zero-tail with full-head denominator, local full RoPE. Tied embedding/output default; untied explicitly optional but separate ablation. Official config initializer_range=.02: we use normal(.02) for LFM shell embedding, all Linear/Conv1d, no bias, norms unit scale. Independent stable module-name seeded streams guarantee identical common same-shape LFM parameters across paired arms; FFNs of different shape need not be identical. Native Spinor original init retained, not reset to .02. Initial random-target CE within .2 of lnV, avoids huge tied logits from PyTorch default embedding std1.

Paired D selected solely by parameter formula and closest baseline I/D to official 3.75; each variant resizes all four FFN widths uniformly, not inactive/dead padding parameters. Both within 1% of requested target. Matched params and input tokens **not** matched executed FLOPs (insert increases work; reduces FFN expansion). Examples:

| vocab | width | baseline I/params | insert I/params | spinor extra params |
|---:|---:|---:|---:|---:|
|260|64|231/249856|220/249936|8528|
|512|64|210/249856|199/249936|8528|
|1024|64|168/250368|156/249680|8528|
|2048|48|208/249984|199/249759|4959|

Compare word-language baseline and insert on same tokenizer/seed/record splits/optimizer schedule, never numerically compare word CE with byte CE. For old untied byte families, separate paired untied sensitivity or report head/tied confound. No code, agentic, quality, novelty, or speed claim yet.

## Validation and gate
Source SHA256 632a461bd461409cb910bc55db9d452dcf6d8f2580b6c4cd99b2f24b81a1aef5; tests 4178c003960280481fe4c1ffb11c8813935404d07aec49955ded204fabf706eb. Dependencies pinned at import: lfm3_reference.py SHA b7a088897865325575c1d5f4077620cd7dec9d3b00add7736a504cf34ec5f23c; delta_spinor.py SHA b902f1f108b1a837984299778b48672cecd03ac374333f0316ced5c438c4707b includes upstream source pins.

7/7 synthetic tests pass: exact registered params and tying (multiple vocab sizes), independent four layers, arbitrary future perturbation and prefix/right-pad causality, all parameter gradients finite/nonzero, initial random-target CE and same-shape common init, initial perturbation of first position influences last position at lag63, deterministic init, optional untied mode, 500k counts. Long-lag influence establishes architectural signal path, not learned retrieval. No multi-doc packing via wrapper or KV caching: each input must be a single consistent document stream/window, fresh forward, never concatenate across docs without explicit mask/reset. Full-sequence CPU reference only; local dense SDPA mask not sparse-kernel throughput. Review before actual fit.
