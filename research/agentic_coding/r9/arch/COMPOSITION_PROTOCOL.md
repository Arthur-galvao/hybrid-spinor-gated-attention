# R9 pure Spinor and minimal integrated loop/SSM/delta/Spinor composition

**Implementation verified, no actual fit by architecture lane.** User wants individual blocks and compositional architectures compared at small matched budgets, not a combinatorial soup. This plan uses one purposeful integrated core and one correction ablation, plus a genuinely attention-free native Spinor control. No new claims about invented blocks, production coding or speed.

## Prior architecture and component choices

Pinned baseline R1/R2 `spinor` = base_v2: input embedding, full prelude GQA, 3 S² spinor blocks (native causal convolution + fixed Green EMA field), 1 GatedTALA global attention (shared base latent 16, per-loop stage latent8, QK norm, partial RoPE and output gate), 1 top2-output MoE per loop; two shared depth iterations with h0 injection; full coda GQA and untied head. `transformer` = loop_gated: 2 gated GQA and 2 MoE per shared loop, same pre/post GQA/injection. Neither original baseline is Mamba nor DeltaNet. V3 source exact pinned upstream 4380e39…. Research published045d4a5….

Community-memo pin9225bd7… and prior reviewed designs:
- [Mamba primary paper](https://arxiv.org/abs/2312.00752): content-dependent selective state-space dynamics; we reuse memo lane's reviewed **real diagonal SSM** with exact normalized ZOH in the S² field, not an official Mamba/Mamba-2/Mamba-3 reproduction.
- [Gated DeltaNet](https://arxiv.org/abs/2412.06464) and [DeltaNet](https://arxiv.org/abs/2406.06484): gated decay and associative overwrite correction, motivates revision/variable tracking; reviewed existing GDN-style component, no native FLA kernel. Tied vs additive isolates correction, not an implementation of an entire published model.
- [Looped Transformers for Length Generalization](https://arxiv.org/abs/2409.15647) motivates shared depth updates, and [Griffin](https://arxiv.org/abs/2402.19427) hybrid recurrence/attention motivates complementary content retrieval and temporal state. The exact composition below is a proposed experimental allocation, not a novelty claim.

Earlier case: R1/R3 showed code NLL gains for base Spinor but no robust exact command win; R2/R5 copying helped synthetic arguments yet failed real trajectory action transfer, R6 linear copy lost argument accuracy. Hence no pointer or copying in composition; initial comparison focuses on minimal causal representation with exact matched budgets, then task-based transfer. Independent pure Mamba, pure DeltaNet, NNT candidates are other agents' lanes.

## Exact pure control: spinor_pure

Uses the upstream `UnifiedLoopedModel("spinor_pure")` path, same research Experts implementation, D80/K16/2 loops and four experts. Embedding→RMSNorm→three unchanged native causal Spinor blocks→shared MoE each loop, original h0 injection, terminal RMSNorm and untied LM head. No pre/post GQA, no GatedTALA, no global/local softmax attention, no standalone SSM/delta/pointer or independent token mixer. Causal sequence mixing is *only* the native Spinor field: depthwise kernel3 causal Conv1d and fixed Green EMA convolution over spin directions, followed by original LLG cross-product update. Bare per-token geometric projection with no temporal field could not use previous tokens, so "pure" means only the native causal Spinor block, not a pointwise map.

Original `spinor_pure` topology differs from V3 base_v2 which adds pre/post and TALA and trainable spin scales; reclaimed parameters reallocated to expert width for matched total budget. It tests whole architecture/capacity allocation, not isolated effect of one component. Does not repeat old 142k pure configuration: exact current byte V260, 250k D80/K16/4 experts/2 loops, new packed action and code workflow/hard task protocols.

## Integrated candidate and matched ablation

For each of two shared depth iterations:
1. h follows h0 reinjection on loop>0 (pinned loop semantics).
2. **S² Spinor + selective Mamba-style SSM**: one native Spinor block, with fixed Green EMA replaced by reviewed FieldSpinorLayer's four-state-per-spin selective diagonal recurrence (input-dependent B/C/dt; exact normalized ZOH as defined in that module). Local native conv and LLG geometry preserved; no separate redundant extra SSM block.
3. **Loop Transformer**: one pinned GatedStandardGQA with QK norm/sigmoid output gate, full causal attention and shared weights each loop. Pre/coda standard GQA same as R1 V3.
4. **Gated Delta memory**: reviewed `DecoupledMemory(mode="tied")` with normalized q/k, FP32 matrix state, channel retention α, same per-head beta for erase/write. Use (P_t=α_t M_{t−1}; M_t=P_t+(eta_t v_t-P_t(eta_t k_t)) k_t^T); read (M_t q_t). 
5. shared four-expert FFN (dense compute all experts; mix top2 output) + residual.

Capacity is allocated across one geometric temporal field, direct causal attention for content-addressing, and delta matrix state for overwrite correction. The SSM is inside geometric field instead of stacking independent token mixers for each architecture name. All module histories reset at each sequence/layer/depth invocation, no prior loop terminal state passed into t=0 (future leakage). 

`loop_spinor_ssm_additive` is exact same tensor graph, init, field, gates, order, projection, FFN width, loop count, attention. **Only correction is disabled**: zero erase term, same beta for write, computed from both erase/write projection means in both modes (thus both parameters remain active), same α. Additive still executes same reference matrix shape, including zero correction computation; not a speed control. This is a better attribution experiment than changing multiple modules simultaneously. Comparison of integrated vs existing base Spinor+TALA/loop Transformer is a bundled architecture contrast; if integrated wins, the exact delta-additive comparison tests contribution of correction, not isolated importance of every component.

## Actual parameter budget / interface

Durable source `hybrid_composition.py` SHA256 `1d6c347620539763d65c3ed84ea0f7d83e2bc5ae27c7854187e91ea4349c3141`. Exact reuse verified before import of `models_mamba.py` SHA608a5bfd58edcfd9887aa3ec7e917e6c4fa5ae7979f0c3bd47ddd751cd3770fb (byte-identical staged reviewed memo source) and `delta_spinor.py` SHAb902f1f108b1a837984299778b48672cecd03ac374333f0316ced5c438c4707b. Shared published R1 base source checks inherited.

`build_model(name, vocab_size=260,target_params=250000,max_seq_len=256)` → nn.Module logits[B,T,260], JSON-safe config. Fixed D80,K16,R2. Width reconciled using actual meta parameter slope and count; not unmatched budget. All registered params trainable and active.

| Component | spinor_pure | integrated delta/additive |
|---|---:|---:|
| Emb/head untied | 41600 | 41600 |
| Pre/post GQA | 0 | 38560 |
| Prelude + coda + FFN norms | 240 | 240 |
| Native spinor blocks | 39168 (3×13056) | 0 |
| Spinor with selective SSM | 0 | 13156 |
| Looped gated GQA | 0 | 25720 |
| Delta memory | 0 | 36144 |
| Expert FFN | 169280 (width176) | 94400 (width98) |
| Direct injection / spin scale | 1 | 2 |
| **Total** | **250289** | **249822** |

Original baseline spinor249692/width109; original loop Transformer249681/width61. Integrated pair bitwise identical state_dict and exact initialization digests (seed701 both58bc04e96063d8d3f403800e2615491f144bae93acf698a63d0332ecf63913e0; seed401 bothd1d621cb6a382e4e8cf6ccb88b5f6d3e8917f1bceb9029d57f4607e5f4564043). Pure seed701 9df7f7f0681ec653524e8c6baf05657711423cbf23e20c112461bad7bd97bc86; seed401 3436d415f42f882321f23ce3fe9f0734d5e7e4fd73992f443e75aea1e6604394. Source/hash/init and config in `composition_manifest.json`, SHA6a754cafe1bd7c3ec6e31f03090829dab111edfa360e1314e88eae891f1926d9.

## Analytic compute shape audit (no physical throughput claim)

Fixed R8 data: P=465600 processed, Q=Σ B L²=90326400, B8 L194 for 300 updates, S=Σ B Σ_stride(L−stride)=3112800 doubling-scan updated positions. Use one multiply-add=2 scalar FLOPs, omit nonlinearities, topk, exact causal triangular optimized work, kernel launches, memory traffic, backward/optimizer. Approximate forward shapes only; actual all experts computed. Original base shape estimate535864627200 (see R8_MATCHED_ARCH_PROTOCOL.md).

- Pure: six native spinor executed blocks, projections153600P, local conv1728P, original length-L EMA576Q; two FFN width176 invocations675840P; router1280P; LM head41600P. Sum `874048 P+576 Q =458984755200`. This omits LLG cross and normalization math. No actual incremental decode cache implemented.
- Integrated: standard outer and one core gated GQA ×2 projection179200P; 4 total attention calls1280Q; two spinor projections51200P/local conv576P; selective SSM per memo estimate2×(864 content-proj+704 scalar coefficients)P =3136P, and2×448S affine scan combinations; two GDN projections143360P and recurrence scalar approx9024P (tied/additive identical primary input/affine shapes, reductions/nonlinear not counted); two FFN width98 invocations376320P; router1280P/head41600P. Sum `805696P+1280Q+896S =493538918400`, ~92% of base's counted shapes. Not a claim of faster training; sequential Delta Python loop and scan allocations may strongly dominate latency.
- 6N×P coarse proxies pure699207350400 and integrated697902739200, similar under parameter matching but not true FLOPs. State per *single invocation* SSM K×4×3=192 FP32 scalars; Delta 4×20×8=640 FP32 scalars, cannot infer whole-model inference memory (GQA still full and model no incremental cache). Pure native EMA implementation length-L convolution also not O(T) full forward.

## Verification and decision

`test_hybrid_composition.py` SHA9918d5cf7d994e25ce3a8b4fac27ea7b96bc1e98a8dcc750033169939a41e7b7: 5/5 CPU checks pass4.149s. Exact actual unique trainables, identical integrated init, all registered params in component breakdown; pure no SDPA invocation even with patched exception/no attention keys; every integrated core called exactly twice and pre/post once; matched tied/additive first token exact with empty memory and later different, matrix shape/dtype correct; B2T194 deterministic model state reset future perturbation, right-pad, truncated-prefix parity, all finite backward gradients and active SSM/delta/gate/attention/spin-scale. No actual task corpus read/training/update.

Common screen fixed R8 packed action seed701/300 B8 and pinned R3 code+workflow or separately authorized hard unseen task/saturation benchmark. Compare pure and integrated with exact spinor/TALA and loop Transformer, compare integrated delta vs its additive same-init ablation. No final, no command execution, local checkpoints only. Engineering gate: meaningful macro/CE/minority improvement and exact arguments/repair quality on harder separate benchmark; replicate seeds before scaling. Composite gain alone does not establish novelty or isolate geometry, and if none improve, reject at 250k rather than force a bigger soup.
