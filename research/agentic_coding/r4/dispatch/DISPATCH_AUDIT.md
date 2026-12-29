# Reuse upstream sparse MoE dispatch
The pinned benchmark's `Experts` subclass overrides `CompactMoEFFN.forward` to compute all four experts, masking all but the two selected. The original parent implementation already uses sparse per-expert gather and index_add. This experimental wrapper simply restores that existing path without altering the router, parameter objects, checkpoint keys, or architecture. It is not a novel MoE.

Tests: four CPU tests passed. Expert forward/input/parameter gradients within declared FP32/FP64 tolerances over six shapes; inactive expert slices have zero gradient; full looped Transformer, base spinor and gated spinor preserve parameters/storage, state keys, logits and gradients within tolerances. CPU BF16 exploratory three shapes T1/13/128: output max abs diff 0, input grad max .015625, one weight-grad max .0078125 (others 0). BF16 is NOT bitwise training parity; must validate BF16/ROCm full training before any production enablement. Nonfinite hidden/unselected outputs can change dense-vs-sparse semantics; finite normal-operation assumptions only.

Expert projection matmuls have exactly 6*N*D*I*E dense arithmetic vs 6*N*D*I*2 sparse arithmetic (multiply-add=2 FLOPs), 2× at E4 top2 ignoring router, masking, activations, gather, launch overhead. **Not total model FLOPs**. Actual throughput depends on routing, kernel shapes, dynamic index overhead and synchronization; existing dense path was chosen for static graphs.

The local single-thread CPU FFN-only AB/BA diagnostic (12 alternating per shape, shared host concurrently training other models) measured median paired ratios:
- B8 T128 D80 I61: 1.821×; range 0.148–3.681.
- B8 T128 D112 I88: 2.204×; range 0.655–4.378.
- B8 T128 D160 I125: 2.030×; range 0.761–3.594.
- B4 T512 D160 I125: 2.111×; range 1.468–5.343.

Wide timing variability means **no controlled speedup claim**; this is a useful candidate for isolated CPU and RX7600/ROCm profiling. Raw timing pairs in sparse_benchmark.json are measurement metadata only. No GPU, no complete training parity, no main changes. Benchmark uses synthetic tensors and runs only known math, never generated commands.

## Whole-model synthetic check at three parameter budgets
Same weights/input/labels; one forward/backward, no optimizer, B2×T128, 6 AB/BA pairs after 2 warmups. CPU was sharing host with multiple training workers. Median paired dense/sparse ratios (min/max):
| Variant | 250k | 500k | 1M |
|---|---:|---:|---:|
| Transformer | 1.226 (0.851–1.429) | 1.016 (0.916–1.157) | 1.439 (0.810–2.257) |
| Base Spinor | 1.809 (0.594–3.707) | 0.911 (0.509–1.789) | 1.302 (0.509–1.622) |
| Gated Spinor | 1.055 (0.604–1.634) | 1.126 (0.545–1.252) | 1.083 (0.749–1.175) |

Every range includes a slowdown and one median is below parity. Despite halving expert matmul arithmetic, actual whole-model speed is inconclusive in this concurrent environment; gated spinor's recurrence/other work evidently can dominate. Re-run isolated before accepting any speed benefit. No long-run training/quality evidence. Only synthetic microbench at 500k/1M, not scaled model training.
