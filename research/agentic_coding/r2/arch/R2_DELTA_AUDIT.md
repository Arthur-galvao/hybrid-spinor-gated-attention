# R2: Local attention + causal gated matrix memory

This is an independent R2 research implementation, not a modification of the running R1 experiment, and not a trained model.

R1 `models.py` snapshot retains SHA256 `84c2d32e0614b5a3fe64223e8fbe9718d78103d673692d7b8332bc306c494891`. R2 `models_r2.py` SHA256 `1dc2f0cb336f4176c0b245d01c9615c8124776e04a4313d734db3b67d2d5db0d`. Upstream pin 4380e39a1a0fb084e73ba3581a5e90a83f515098. Source is isolated in the R2 architecture directory.

## Hypothesis and controls

R1 `spinor_local` combines gated spinors, W32 sliding-window prelude/coda GQA and global TALA. R2 preserves the spinor family and W32 outer attention modules, removes global TALA and its unused base-latent projection, and tests two learned causal matrix-memory rules. Both candidates have identical model graphs, tensor shapes, count, seeded initial weights, gates, normalized keys/queries, and projection sizes. Only state update differs.

Let M ∈ R^(V×K) denote a per-head state; q,k unit normalized, α and β are learned per-token, per-head sigmoid gates.
- Delta: P_t = α_t M_(t−1); M_t = P_t + β_t(v_t − P_t k_t) k_tᵀ.
- Additive matched control: P_t = α_t M_(t−1); M_t = P_t + β_t v_t k_tᵀ.
- Read: y_t = M_t q_t, followed by a learned output gate and projection.
- Initial M_-1=0 by default at **each core invocation**. FP32 recurrent state and read/update arithmetic (autocast explicitly disabled there). Projection dtype can be lower precision. α=.9, β=.5 at initialization.
- This is motivated by the ability to correct/overwrite a previously stored identifier or value, relevant to tool outputs/agent state. A new value at the same exact key with α=β=1 replaces old value in delta; additive sums it. This property was tested as an algebraic example, not a task effectiveness claim.

The additional `plain_transformer` baseline is a conventional two-independent-block gated GQA + dense SwiGLU decoder with no weight-sharing loop, no MoE, untied embedding and head. It is a secondary diagnostic baseline, not a one-factor ablation or iso-FLOP comparison.

| Model | 250k params | 500k params | 1M params |
|---|---:|---:|---:|
| spinor_delta | 250293 | 500225 | 999093 |
| spinor_additive | 250293 | 500225 | 999093 |
| plain_transformer | 250240 | 499968 | 1000320 |

All counts include embeddings/head; vocabulary 260. Delta/additive paired candidate differs from R1 local by only 32 fewer registered parameters at 250k (250,293 vs 250,325), same d_exp=108. Source's unused 3 spin_scales remain included in counts for fidelity. D=80/112/160 respectively; heads=4; matrix dims V/K=20/8, 28/11, 40/16.

## Complexity and memory

Per timestep per head, delta costs one matrix-vector prediction, one rank-one update, one matrix-vector read, and retention scaling: O(VK). Additive omits prediction. Persistent FP32 matrix state of *one invocation* costs B×H×V×K×4 bytes (2.5 KiB at B=1, 250k; 4.8125 KiB at 500k; 10 KiB at 1M). This is not whole-model inference memory. Exact model-level incremental decoding would need distinct recurrent state per executed loop and spinor causal histories plus sliding GQA caches; not implemented. The reference attention modules execute a dense masked SDPA path, and source spinor EMA convolution is not a streaming kernel. The module supports optional explicit state for chunked forward and demonstrated chunk-valid equivalence, but full-model streaming not claimed.

Reference Python loop is linear in time, but sequential, with autograd graph/activation storage growing with sequence length O(T H V K). It may have substantially worse wall time than GPU-optimized SDPA. No optimized scan, fused kernel, throughput, quality, VRAM or empirical novelty result is claimed. The delta affine transition (I−βkkᵀ) permits theoretical associativity but naïvely parallelizing dense K×K transition products would add significant compute/memory. Defer optimized chunked kernels until equal-budget screening shows a useful gain.

Conditional stability observation: when ||k||₂≤1 and β∈[0,1], the spectral norm of I−βkkᵀ is ≤1. Therefore ||M_t||_F ≤ α||M_(t−1)||_F + β||v_t||₂ for each head. This is real-arithmetic conditional reasoning, not a Lean proof, floating-point guarantee or empirical long-context stability claim; α can approach 1, and gradients may still have issues.

## CPU verification

`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m r2.arch.test_r2`

PyTorch 2.7.1 CPU. 5/5 tests passed in 2.770 s:
- Delta and additive recurrence vs independent dense-transition oracle in FP32, forward/final matrix and all q/k/v/gate input gradients, 3 sequence lengths (1/7/33) × 2 rules.
- Known overwrite versus additive accumulation, β=0 yields zero state from zero initial state.
- Matrix-memory module segmented carry vs complete sequence, CPU BF16 autocast keeps finite FP32 matrix state.
- Parameter counts matching targets (≤0.3% tolerance); exact same seeded state_dict for delta and additive at all 3 budgets.
- Deterministic causal full-model forward, future perturbation and truncated-prefix invariance, finite gradients/nonzero trainable write-gate gradients, and distinguishable delta/add outputs.

No training run pending or concurrent; R1 must complete before selecting R2 hypotheses, and lower-scale evidence should gate scale.
