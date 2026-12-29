# R6 hypothesis: cumulative positive-kernel copy memory
R5's conventional causal softmax copy mechanism improves grounding in one seed, but stores a B×T×T score matrix in the reference and would need copy keys/history for incremental inference. Linear-attention-style positive kernel is known prior art, not novel. Explicit architecture test: keep R5's rank-8 q/k/gate, LM core and registered parameter objects unchanged; replace only copy weighting by normalized nonnegative feature dot product, phi(z)=softplus(z)+1e-6. This is exact for that kernel, **not** exact or proven approximation to original softmax pointer.

For visible raw byte x_t, q_t,k_t in positive R^r and A_{t-1} in R^(r×256):
- A_t = A_(t-1) + k_t e_(x_t)^T (skip specials)
- c_t = q_t^T A_t / (q_t^T A_t 1)
- no visible byte => exact LM fallback; otherwise same log-space gated mixture as R5.

The dense positive-kernel causal oracle computes identical numerator by summing q_t·k_j per source byte. Scatter duplicate source bytes, causal current input x_t predicts y_(t+1), no future. kernel_copy carries explicit A for prior contiguous chunks; only the pointer component's state is fixed, not complete model cache. FP32 rank8 vocabulary256 state costs 8 KiB at batch1 or 8 KiB per sequence, independent of T, before current backbone. Runtime reference per-step O(r×256) plus key update vs full attention O(T×r); for short T, kernel can be more expensive; at long context it avoids all T² scores. Training implementation chunked cumsum stores B×chunk×rank×256 updates and autograd still grows with T; no whole-model GPU throughput, training-memory or streaming-model claims. Positive features and accumulated state can have numeric issues at extreme scales; BF16/GPU parity not verified.

Control: dense softmax copy vs kernel copy at identical weights/params. Scrambled byte mapping remains same optional matched identity control. Test long-history overwrite/rare argument exactness, code BPC, action and repair hidden-pass, measure actual timing/memory including backbone, compare at matched bytes not just tokens. Only promote if replicated, with an optimized kernel. No final access, no model training here.

Three local CPU tests passed: dense positive kernel oracle (including gradients for 6 cases), full vs chunked state parity in FP64, exact same model state_dict as R5 and full-model causal output, normalization and finite pointer gradients. Independent review pending. 
