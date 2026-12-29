# R3 architecture lane: two discriminating paired hypotheses

R3 source is independent of active R1/R2 benchmarks. No data was downloaded or trained on, no GPU was used, and no result about coding quality, throughput, total VRAM, or novelty is asserted.

**Pinned ancestors:** Hybrid Spinor 4380e39a1a0fb084e73ba3581a5e90a83f515098; Community Memo 9225bd7d8e1158157f05592549c9398cd3837f56. Read the memo lane notes for motivations and external paper provenance. R1 and R2 files were copied without modifying their existing paths.

| Source | SHA-256 |
|---|---|
| models.py (R1) | 84c2d32e0614b5a3fe64223e8fbe9718d78103d673692d7b8332bc306c494891 |
| models_r2.py (R2) | 1dc2f0cb336f4176c0b245d01c9615c8124776e04a4313d734db3b67d2d5db0d |
| models_r3.py | 50e5f3244277ced7734fb599afb77f429d3f1d2f4ebe1751296f33ee17d4b4c0 |
| test_r3.py | b65a2d83e2d8d16a353b75ca7fc092308b1cd81af99bfa86c0 |

## Hypothesis A: two streams, depth refinement and horizontal history

Inspired by the community memo Recurloop hypothesis; this is not a reproduction of Recurloop. Both variants retain exact upstream gated spinor core topology and two loops, with outer full GQA (not W32). Original depth residual h carries information from loop to loop and h0 identity is injected as in upstream. A separate token-context state is constructed **from the completed previous loop's** output, before injection into the new loop. This creates a causal horizontal path without feeding a token's current-loop output back into itself.

For incoming depth residual h^(r−1)_t, define:
- z_t = RMSNorm(h^(r−1)_t)
- a_t = sigmoid(w_a ⊙ z_t + b_a)
- v_t = w_v ⊙ z_t
- g_t = sigmoid(w_g ⊙ z_t + b_g)
- dual_history: m_t = a_t ⊙ m_(t−1) + (1−a_t) ⊙ v_t, initialized m_−1=0.
- dual_shift matched control: m_t = (1−a_t) ⊙ v_t (zero prior history every token).
- Both read **m_(t−1)** only, via h_in = h^(r−1)_t + original_injection*h0_t + g_t ⊙ m_(t−1).

The two rules share the same gates, projections, width, seed initialization, number of loops and token budget; the only difference is persistence of old state through the horizontal recurrence. The first token has no history, second token reads exactly the same first write; outputs of the two models agree at the first two positions in the controlled check. This is a stronger ablation than introducing multiple unrelated model changes. One-loop mode has no inserted inter-loop path; API rejects n_loops<2 for these experimental names. A diagnostic forcing one loop verifies both paired rules then produce bitwise identical outputs. History is reset on every full forward; no cross-document carry.

**Note:** original core spinor cells carry B×T×K×C×3 state across layers/loops, distinct from the explicit temporal recurrence above. Do not call original spinor state horizontal memory. Our separate history branch does not produce incremental cached model decoding either. It reads previous-loop contexts of all tokens from a full forward.

## Hypothesis B: is spinor geometry needed?

The R2 delta/additive variants provide W32 causal outer GQA, a core matrix memory, shared MoE and input-injected loops. R3 `no_spinor_delta` and `no_spinor_additive` remove all three spinor layers and their cell parameters; no dead spinor parameters remain. They keep local prelude/coda, memory rule, all other read/write gates, LM head/input embeddings, MoE routing and loop count. Reclaimed parameter budget increases FFN expert width. A direct comparison to R2 spinor_delta therefore tests the *capacity allocation* decision at matched parameter count, not a pure geometry intervention at fixed compute. The two R3 no-spinor rules themselves isolate delta vs additive state update with bitwise matched initialization. This separates two questions: does memory overwrite help, and is spinor capacity worthwhile compared to more FFN capacity?

Full-model temporal state caching still unimplemented. The R2 matrix memory has explicit FP32 per invocation state but outer attention and all other model operations remain full-forward.

## Count and shape audit

Vocabulary 260, D = 80/112/160, two loops, untied input embeddings and LM head included, four experts. Target-specific widths as below.

| R3 name | 250k count / FFN width | 500k count / FFN width | 1M count / FFN width |
|---|---:|---:|---:|
| dual_history | 249845 / 107 | 499937 / 177 | 999485 / 260 |
| dual_shift | 249845 / 107 | 499937 / 177 | 999485 / 260 |
| no_spinor_delta | 249849 / 150 | 500313 / 236 | 999529 / 345 |
| no_spinor_additive | 249849 / 150 | 500313 / 236 | 999529 / 345 |

At 250k R1 spinor_gated is 250325 (width108), R2 spinor_delta 250293 (width108). Dual branch adds 6D registered weights (norm + diagonal proposal + two diagonal gate weights and biases), 480 at D80. Its budget reconciliation reduces width by one, saving 960 parameters; thus 249845. It preserves original three unused spin_scales exactly as upstream. No-spinor variants remove those plus all spinor/cell machinery; both have no missing backward gradients in smoke check.

### FLOP shapes (analytic counts, not timed, not complete hardware FLOPs)

Use one multiply-add = two floating operations. The pair-specific input/output gates, normalization, activation, router, residual, mask and softmax operations are omitted where explicitly identified.

- Dual history branch theoretical sequential recurrence is O(BTD) work, O(BD) state. The vectorized doubling scan used here has O(BTD log T) scalar work and O(log T) dependency depth; materializes intermediate tensors. For T=64 the scan visits sum(T−offset) = 321 positions per channel over offsets 1,2,4,8,16,32; each combine uses 2 multiplications and 1 addition, i.e. about 77,040 scalar ops per B=1,D=80 inter-loop scan before gate/norm/concats. The matched shift variant has no scan combines, so **not iso-FLOP** even though dimensions/init are equal. Both sides retain full-GQA pre/post and core TALA.
- R2/R3 matrix memory at D80 has 4 heads, K=8, V=20. q,k each project D→32; v,out gate,out projection each D→80; write gate D→8. Total projection multiply-adds 2D(2×32+3×80+8)=49,920 FLOPs per token per recurrence ignoring biases/norm/sigmoids. State H×V×K=640 FP32 elements (2.5 KiB per B=1 invocation). Delta prediction and read each approximately 2HVK=1280 FLOPs, retention scaling 640, rank-one update multiply/add 1280, plus error/β vector ops. Additive omits prediction and error subtraction. Both are still Python sequential references, no fused kernels. Actual training activations grow with T.
- Original Expert implementation computes all four experts, so 3 dense matrix products per expert ≈6 E D d_exp FLOPs/token/loop ignoring routing etc. R2 width108 =>207,360; non-spinor width150 =>288,000; extra 80,640. Dual width107 =>205,440. These are actual shape-based matmul counts, not top2 theoretical-active-only costs.
- Removed spinor blocks at D80,K16,C4: token projections to_spin,to_field,to_damp,out_proj ≈20DK=25,600 FLOPs per block/token; shared cell update gate 2DK=2,560; 3×3 cell query/value 4×9KC=2,304; attention products 12KC²=3,072; two 3→1 readout projections 12KC=768. Three blocks total ≈102,912 projection/attention FLOPs per token/loop removed, minus extra 80,640 FFN ⇒ about 22,272 fewer from these specific matmul shapes. This does NOT account for normalization/cross products/gating/log-decay operations/EMA convolution (source uses a length-T depthwise kernel), kernel launch overhead, RAM bandwidth or dense masked W32 SDPA. Do not interpret it as a throughput prediction. No-spinor local SDPA pre/post is still dense masked attention and not physically O(TW) by implementation.

If later comparing quality, match token budgets first, and separately estimate/measure compute to report NLL vs FLOPs/time. No claiming iso-FLOP simply because count is matched.

## Verification

CPU PyTorch 2.7.1, single thread; no training, run `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m r3.arch.test_r3`.

5/5 passed in 2.295s:
1. Strict horizontal state vs independent sequential oracle and input/retention grads for both rules, T=1/2/7/33; no current last-token write affects any returned history read, first read zero.
2. Known longer-history example (0,1,.5,.25) vs shift (0,1,0,0).
3. All four architectures target counts within 0.3% at 250k/500k/1M and exact paired seeded state_dicts; no spinor/cell keys in no-spinor models.
4. Full-model deterministic causal forward, future perturbation and truncated-prefix parity, finite backward gradients, nonzero new history gate/proposal gradients; no-spinor variants have no inactive parameters.
5. Dual modes identical in diagnostic forced one-loop execution (inter-loop read inactive).

**Next test if permitted by earlier results:** use same heldout agentic-code data and budgets as previous rounds; predeclare model pairs and compare long-gap overwrite/dependency tasks. History must beat one-token-shift matched control before crediting recurrence. No-spinor delta should be compared to both no-spinor additive and R2 spinor delta; consider iso-compute separately. Do not train or scale these architectures without lower-tier screening and review.
