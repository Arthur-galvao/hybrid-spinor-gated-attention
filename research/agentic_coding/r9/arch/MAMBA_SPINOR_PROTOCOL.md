# R9: interaction between Spinor geometry and selective diagonal SSM

**Untrained candidate, CPU reference only.** Files `models_mamba.py`, `test_models_mamba.py` are standalone relative-layout adapters for the previously validated pinned Spinor architecture. No external implementation executed, no actual data read or model fit, no checkpoint or final access.

## Prior art and decision
Read exact Community Memo commit [9225bd7](https://github.com/Arthur-galvao/community-memo/tree/9225bd7d8e1158157f05592549c9398cd3837f56), especially [Mapas/arquiteturas.md](https://github.com/Arthur-galvao/community-memo/blob/9225bd7d8e1158157f05592549c9398cd3837f56/Mapas/arquiteturas.md) and its [Mamba-3 entry](https://github.com/Arthur-galvao/community-memo/blob/9225bd7d8e1158157f05592549c9398cd3837f56/Papers/arquiteturas/2603.15569-mamba-3-improved-sequence-modeling-using-state-space.md) and Griffin entry. Verified original sources:
- [Gu & Dao, Mamba](https://arxiv.org/abs/2312.00752), input-dependent transition/read/write, associative hardware-aware scan. [Official Mamba-1 architecture source](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba_simple.py) default state16, expand2, causal conv4, input-dependent dt/B/C. [Official HF config 130m](https://huggingface.co/state-spaces/mamba-130m-hf/blob/main/config.json) D768/intermediate1536/layers24/state16; our tiny state4 per spin coordinate is deliberate budget and does not reproduce its architecture.
- [Dao & Gu, structured state-space duality/Mamba-2](https://arxiv.org/abs/2405.21060); [official Mamba2-130m config](https://huggingface.co/state-spaces/mamba2-130m/blob/main/config.json) D768/24 layers, tied embeddings, no attention or FFN intermediate. Native GPU-oriented SSD and measured hardware improvements do not transfer to our PyTorch CPU scan.
- [Mamba-3](https://arxiv.org/abs/2603.15569) (2026): complex-valued updates/discretization/MIMO target richer state tracking. This inspires geometric/rotation hypotheses, but our candidate is a **real diagonal** SSM, not Mamba-3 reproduction. [Griffin](https://arxiv.org/abs/2402.19427) established recurrence + local attention hybrids, so such a generic hybrid is not novel.

Prior pinned R1 already has `spinor_selective` changing a single EMA retention with input; this is a different experiment: multi-state (4 timescales), input-dependent B/C, with content-conditioned time step vs same-parameter read-only time-gate control, inside **base_v2** (not the four-cell variant). Retain the unit direction and LLG update, local convolution, prelude/coda full GQA, TALA, FFN, injection, loops, embedding and LM head. Do not conflate S²-valued direction with representation-theory spinors or assume SO(3) equivariance (B/C/dt are learned from direction components and break generic rotation invariance).

## Design: controlled geometry-selective state interaction
For each position t, channel k, choose direction vector u_tk∈R³ from existing normalized spin projection. Continuous diagonal state per coordinate/mode: dH/dτ = −λH + λ B(u)u, with λ=exp(clamp(log_rate,−8,6))>0. Assume piecewise constant B and u over positive step Δ=softplus(bias+g(u)); exact zero-order-hold transition under this defined ODE:

```
a_tkn = exp(−Δ_tk λ_kn)
w_tkn = (1−a_tkn) B_tkn u_tk
H_tkn = a_tkn H_(t-1)kn + w_tkn
field_tk = Σ_n C_tkn H_tkn
```

B and C = 1/sqrt(4) + 0.5 tanh(linear projections), input-dependent; content step g=tanh(linear scalar). λ initialized from .25–1; per-spin Δ bias −1..0.2. Use `-expm1(-Δλ)` for stable write factor. This is an exact normalized ZOH for the stated ODE, not direct copying of Mamba's discretization implementation. State carries 3 coordinates, coefficients shared across axes. The field replaces original Green EMA in the LLG torque update, preserving original local convolution and downstream geometry. Thus a tool observation can alter temporal retention of nearby values in the geometric field, not merely what next-token readout does.

**Matched control:** `spinor_ssm_read_control`: same input projection, input-dependent B/C and per-spin/mode λ, static Δ=softplus(bias). Apply g to readout only, multiplying by (1+0.5g). Both have identical active trainable parameters and initial tensors. This doesn't isolate every possible change of read vs update (different functional placement necessarily differs); it isolates direct token-conditioned retention vs confounding added memory capacity and nonlinear gates. If the selective arm cannot outperform control on temporal overwrite/revision/conflict, preserve the simpler read-gated scheme or baseline. No claimed novelty for SSM or gating.

CPU reference uses associative affine scan: composition (a₂,w₂)∘(a₁,w₁)=(a₂a₁, w₂+a₂w₁). Inclusive doubling uses O(log T) stages, **O(T log T) work**, no division of products and no unstable inversion. Sequential or efficient parallel scan could later realize O(T) work, not implemented/benchmarked. FP32 computation under normal CPU float32 training; FP64 numerical tests; no support claim for full mixed-precision model casting. Stable decay in [0,1], bounded B/C/gates, no nonfinite division. Clamp λ logs only for robustness (gradient zero outside bound). State API `initial`, bool `reset` (clear previous state at marked t, keep current write), `return_state` enable independent chunk/serial equivalence testing. State shape per layer use B×K×4×3, 192 scalars/sample. Full LM calls the mixer from zero each separate sequence, batch row, layer, depth iteration; no hidden cross-sequence carry. Within-row BOS reset is not injected into full LM (consistent with frozen code sampler's other mixers); full model retains global GQA/TALA, so no full sequence segment isolation or constant full-model decode-memory claim.

## Interface / parameter budget
Same baseline R1/R2 source `models.py` SHA84c2d32… and exact vendored upstream hashes verified before import. Supports sibling `research/agentic_coding/r2/arch` or r1/arch; durable worktree fallback uses spinor-r8-recovery adjacent tree, only accepts pinned bytes. No source files are copied or altered.

`build_model(name,vocab_size=260,target_params=250000,max_seq_len=256)` → logits[B,T,260], config JSON-safe.

| Variant | Trainable params actual | d / K / loops | Expert width |
|---|---:|---|---:|
| pinned Spinor base_v2 (reference) |249692|80/16/2|109|
| spinor_ssm_selective |249992|80/16/2|109|
| spinor_ssm_read_control |249992|80/16/2|109|

Each SSM has λ log_rate K×4=64, dt_bias K=16, linear(3→9) 27+9=36: total116; replaces old 16-param log_decay, +100×3 layers=300. Both controls have all SSM parameters used, tied embeddings false, same width as base. Uses existing full dense routed FFN (all experts computed). First builder restricts V260 and 250k, no unapproved scaling.

## Analytic work estimate (not exact FLOPs or timing)
Use parent R8 matched protocol's padded count P=465600 positions and Q=90326400 summed B×T², B8,T194 in 300 steps. Base spinor reference shape count forward 790848P+1856Q, including approximate 6 EMA convolutions =576Q. Replace EMA with SSM:
- Per spin layer-position: 864 FLOPs content projection (2×16×3×9 MACs), approximate 704 transition/write/read/gate scalar arithmetic (64 exponent multiply + 64 gain/ B multiply + 192 write + 192 read + 144 reductions + 48 read gate). Ignore exp, expm1, softplus, tanh, bias/add, clamps, other norms, memory copies, autograd tape; no exact equivalence of nonlinear costs.
- Scan combines K×N=64 scalar a and 192 state coordinates: 448 FLOPs per updated position (64 a mult + 192 mult + 192 add). Sum for T194, strides1,2,4,8,16,32,64,128: Σ(T−stride)=1297 per sample. Across B×updates, S=3,112,800 updated positions. Six spin layer calls per forward.
- Approximate shape arithmetic = 790848P + 1280Q + 6×1568P + 6×448S = 496,584,192,000 FLOPs, vs base 535,864,627,200 (~7.3% lower counted arithmetic, **not measured**). Actual scan allocates O(T log T) intermediates in backprop; CPU memory traffic, exp/tanh, GQA, FFN implementation, top-k and backward can erase benefit. No physical performance inference. Both control and selective same main projections/scan/state size, minor elementwise differences in step/read placement. At decode, local recurrent SSM storage only fixed, upstream attention and code paths remain non-streaming.

## Tests and promotion criteria
`python -m unittest -v test_models_mamba` with torch2.7.1 CPU and sibling pinned sources. Six tests PASS: serial vs scan FP64 forward/gradient for T1–33 with arbitrary initial/reset; chunk carry and reset parity; finite extreme decay rates; exact count/init state tensors and removed unused old decay; full-model arbitrary future/right-padding/natural-prefix parity and fresh state across calls; synthetic mixed full-vocab and restricted action CE finite gradient for every memory param. Additional synthetic B8/T194/260 action backward passed both with lengths64–194; no optimizer step, no hidden data used.

Coordinate common trainer: Screen A R8 packed action-only seed701 300/B8/T256 same 2400 labels, 465600 processed positions, same packed bytes and baseline/control. Do not run without reviewer. Compare exact all-model matched budget; +3pp macro vs base and control, improved aggregate minority counts and ≥2 minority recalls, raw decline≤2pp and no material CE loss as engineering screen; replicate seeds and compare strong classical packed baseline before scale. Task B same pinned R3 code+workflow argument eval (byte V260, full-vocab action and generated strict argument parsing), no final; distinct test of transfer. A gain only in MQAR or only restricted action proxy doesn't establish real agentic coding. If selective wins over same-capacity control and base, investigate real trajectory state tracking; test rotations/complex SSM and local memory only after controlled evidence, not generic Mamba novelty. No long training, final data or checkpoints in this lane.
