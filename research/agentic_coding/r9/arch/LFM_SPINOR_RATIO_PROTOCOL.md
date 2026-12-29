# Pure LFM3-inspired convolution block × repeated native Spinor: matched ratios

**Architecture implementation verified; no task fit by this lane.** User specifically requested ratios of Spinor stages per LFM primitive, pure before NNT. Stage candidates for common reviewed benchmark only; no final data access.

## Exact official source and scope

Memo independently inspected **LiquidAI/LFM3-1.7B** at official revision `f72dfe953f534820b0cbbbff63b003fd2d43ced5`, no checkpoint weights or remote code execution. See [official config](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/config.json), [official modeling source](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/modeling_lfm3.py), [Liquid architecture explanation](https://www.liquid.ai/blog/lfm3). Memo's verified metadata, equations and source SHA are copied into `LFM3_REFERENCE.md`. Official checkpoint uses D2048/I7680, tied V128000, 24 layers: 13 gated short-conv K7, 6 full attention and 5 sliding attention, H16/KV4, sandwich RMSNorm residuals and SwiGLU. We do **not** claim to implement/train this whole architecture, use official weights or reproduce its quality.

Select its dominant **single convolution decoder type** (13/24 official layers) to isolate the effect of changing native Spinor stage count, not add a tri-hybrid attention schedule confound. Independently implemented memo primitive `LFM3Block` retains gated short depthwise conv with bilinear B,C gates, pre/post mixer RMSNorm, pre/post SwiGLU FFN normalization and both residuals. Exact frozen reference `lfm3_reference.py` SHA256 `b7a088897865325575c1d5f4077620cd7dec9d3b00add7736a504cf34ec5f23c` reused byte-identically; primitive tests6/6 audited.

## Pure ratio macroblock

Each macroblock owns **one** native causal S² Spinor layer with original K-channel local field convolution and Green EMA, plus **one** LFM3-inspired conv decoder layer. No other SSM/delta/attention/NNT inside these pure ratio arms. Untied research byte V260, embedding/terminal LM head and simple pre/post RMSNorm same across ratios. A learned scalar initialized0.5 scales every native S² residual. For ratio n∈{3,6,9}, run the *same* native S² stage n times in depth, recomputing its causal field from the current h each time, then run LFM3Block once. LFM3Block already includes residuals; no duplicate outer residual.

```
h = pre_norm(emb(x))
repeat n times: h = h + shared_spin_scale * native_spinor(h)
h = LFM3_conv_block(h)  # already returns residual-updated sequence
logits = lm_head(post_norm(h))
```

Ratio = **executed shared Spinor stages : executed one LFM conv decoder**, not unique weights. All ratio arms have identical state_dict/tensor init and parameter count; only number of depth calls differs. This is not compute-matched. Depth recurrence is distinct from native spinor's temporal causal conv+EMA and LFM gated short convolution; no final state carried between calls. Why share? Keeping D, FFN width, unique parameter tensor layout and seed fixed gives a clean test of extra repeated geometry/refinement, instead of confounding ratio with more capacity. An independent-layer ratio experiment would be a different capacity allocation, deferred. 
LFM-conv-only reference uses one matched-budget conv block, no Spinor parameters allocated; extra FFN capacity makes it an iso-budget architecture baseline, not exact same state_dict.

### Counts and reusable unit API

Durable `lfm_spinor.py` SHA25640093a79a9592a97051b2b664ba64b756ba1f4c926b4bd210cf6070389e41d5b. `build_model(name,vocab_size=260,target_params=250000,max_seq_len=256)` returns logits[B,T,V], JSON-safe config, locked250k/byte screen.

| Variant | Unique/trainable params | D | K | LFM FFN hidden | Unique/exec Spinor | Unique/exec LFM |
|---|---:|---:|---:|---:|---:|---:|
| spinor_lfm3_3to1 | 250040 |104|21|414|1/3|1/1|
| spinor_lfm3_6to1 | 250040 |104|21|414|1/6|1/1|
| spinor_lfm3_9to1 | 250040 |104|21|414|1/9|1/1|
| lfm3_conv_only | 250016 |104|0|485|0/0|1/1|

D104 chosen because ratio arms require FFN expansion I≈414 (3.98× D), close to official LFM3 expansion3.75 rather than accidentally oversizing FFN at D80. This differs from older D80 Spinor baseline; cross-family comparison is matched parameter count, not identical width. Ratio within-family contrast is exact. Each ratio has native Spinor22175 + shared scale1, LFM conv layer173576 (4D²+7D+3DI+4D), untied embeddings/head54080, outer RMS scales208; sum250040. LFM-only one conv layer195728 +54288 embedding/head/norm; sum250016. All params live.

Reusable `SpinorLFMUnit(d,ratio,hidden_dim,kind='conv')` → residual-updated B,T,d; K=max(4,round(d/5)), ratio0/3/6/9 supported. Independent instances own distinct weights, only repeated stages inside individual cell share. NNT agent uses this exact class for independent 2×2 nodes instead of a new unreviewed approximation; do not add outer residual again. Shared primitive supports other layer kinds but current screen locks conv to avoid mixing additional hypotheses.

## Compute-shape forecast and honest confound

Packed R8 P=465600 processed, Q=90326400 ΣB L². LFM projection/FFN/conv shape per token =8D²+14D+6DI ≈346320 for I414; LM head2DV=54080. Combined400400P. Each native Spinor stage projection20DK=43680 per token, kernel3 depthwise conv378P, length-T Green EMA126Q. Thus ratio r conditional forward shape:
`(400400 + 44058r)P + 126rQ`.
LFM-only I485 shape444704P. Ignoring nonlinearities, norms, LLG cross-products, gate scalar ops, memory/workspaces, backward and actual kernels:

| Arm | Forward shape arithmetic (not measured FLOPs) |
|---|---:|
| LFM conv-only | 207054182400 |
| 3:1 | 282109833600 |
| 6:1 | 377793427200 |
| 9:1 | 473477020800 |

Ratio9 uses ~1.68× counted shape work vs ratio3 at identical unique parameters. More depth can improve/refine or degrade stability, but quality gain is not automatically capacity gain or efficiency. Full native EMA convolution is length-T in reference; no whole-model linear-time/constant-VRAM claim. Benchmark fixed labels/text budget, report actual elapsed/processed positions and separate conditional cost; later any quality winner needs equal-compute comparison or Pareto assessment.

## Tested and review

`test_lfm_spinor.py` SHA867a2fbc7654f224035437e219d50d12717b875c93da6eaf37fe2e20b40508c4: 4/4 in7.578s CPU synthetic checks (paired exact params/initial weights and RNG, LFM-only no dead spinor, exact hook execution3/6/9 then1, no SDPA in conv variants, reusable independent D32/40 macrocell, full B2T194 future/padding/truncation invariance and deterministic reset, every registered weight finite/nonzero gradient). Independent reviewer reran6 primitive +4 ratio tests and approved **architecture only**. No optimizer/task data/final run.

Manifest `lfm_spinor_manifest.json` SHA131d9a363798e2ae199d502e1d9d5c58dcf802fd1d0b50b07b7cc16f25a48ad3 pins source, dependencies and actual init digests for seed701/401; all ratios seed701802a813f1b5e99bc9147f84b7597ae6cd5d25bf131893529cbf640851b7b2cf4, seed4012ae0631a07e76a3406519fdd14bc3eaef5de3147a033b75ba973d5c89b40553e.

Common bench must freeze exact candidate and task gates before fit. Compare ratio arms vs LFM-only, native Spinor pure, and loop/TALA baselines on same packed action and code/hard unseen benchmark. Ratio trend at single seed is exploratory; use exact terminal metrics, no retuning or final, no automatic promotion to large model. If larger ratio hurts/does not improve quality, reject extra unroll cost. User's NNT composition is separate topology comparison, not part of pure ratio inference.
