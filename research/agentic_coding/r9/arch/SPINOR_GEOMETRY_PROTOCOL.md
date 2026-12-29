# R9 exact-weight Spinor interventions: no global attention and direct tangent geometry

**Implementation and synthetic correctness/CPU probe only, no candidate trained on task data.** Scope: first 250k screen under common packed real-action protocol. Parent owns approval/scheduling; do not fit, access final, or change stage while screening.

## Prior art and experimental choices

Community memo **pinned** at `9225bd7d8e1158157f05592549c9398cd3837f56` was directly consulted, particularly:
- [Griffin memo](https://github.com/Arthur-galvao/community-memo/blob/9225bd7d8e1158157f05592549c9398cd3837f56/Papers/arquiteturas/2402.19427-griffin-mixing-gated-linear-recurrences-with-local.md) and [primary Griffin paper](https://arxiv.org/abs/2402.19427): gated recurrent and local-hybrid architectures demonstrate why removal of full attention is plausible, but not proven for tiny Spinor or agent actions.
- [Gated linear attention memo](https://github.com/Arthur-galvao/community-memo/blob/9225bd7d8e1158157f05592549c9398cd3837f56/Papers/arquiteturas/2312.06635-gated-linear-attention-transformers-with-hardware-efficient.md) and [primary GLA paper](https://arxiv.org/abs/2312.06635): data-dependent retention and I/O-aware algorithms; asymptotic state alone is not throughput evidence.
- [BASED recall-throughput memo](https://github.com/Arthur-galvao/community-memo/blob/9225bd7d8e1158157f05592549c9398cd3837f56/Papers/arquiteturas/2402.18668-simple-linear-attention-language-models-balance-the-recall.md) / [primary paper](https://arxiv.org/abs/2402.18668): fixed recurrent state can erode contextual recall; hybrid attention balances that tradeoff. [DeltaNet](https://arxiv.org/abs/2406.06484) also motivates separate recurrence and explicit associative recall, not a claim any recurrence is universally better.
- [RecurrentGemma primary report](https://arxiv.org/abs/2404.07839) supplies larger-scale open model context (Griffin 2B/9B); different data/compute and unsuitable as direct tiny-param comparator.

R1 base and local were Pareto candidates by descriptive NLL, but 0/24 greedy exact in R1. R3 base-v2 gives code-NLL/first-action tradeoff, not exact gain. The prior repo's strict pure spinor MQAR collapsed close to chance; simply deleting attention also changes parameter allocation. Therefore implement two cleaner **same-tensor** interventions: remove pairwise interaction while retaining all original projections via a causal recurrence; and isolate rotational direction of LLG update against a magnitude-matched tangent step. Neither adds capacity; novelty unproven. R2/R5 pointer losses/copying and R6 kernel memory results do not warrant mixing new argument or pointer mechanisms into the actual action-only benchmark.

## Exact architecture pair and model API

File `spinor_geometry.py`, SHA256 `4a0a19efe8611019d6d0de4fe59d4e55d2868ba1ace8f65b5e0e7058b094d81e`; standalone import, function `build_model(name, vocab_size=260,target_params=250000,max_seq_len=256)` → trainable logits B,T,260 and JSON-safe config. Calls pinned R2 copy of R1 models.py SHA256 `84c2d32e0614b5a3fe64223e8fbe9718d78103d673692d7b8332bc306c494891` with exact upstream files verified. Upstream pin4380e39…, published research045d4a5….

| Arm | Actual unique/trainable params | D/K/loops/expert width | Single intervention |
|---|---:|---|---|
| spinor (matched base) | 249692 | 80/16/2/109 | original global GQA pre/post, TALA core, S² LLG |
| spinor_no_global | 249692 | same | replace all pairwise attention with causal normalized gated EMA |
| spinor_tangent | 249692 | same | direct tangent versus original rotational LLG update |

At seed701 each new arm has bitwise identical state_dict keys/weights and exact global RNG state compared to pinned base_v2. All original parameters active, no tied vocab changes, no FFN-width reconciliation or unused new parameters. Replace original exact modules by same-layout subclasses and strict copied states, inside fork_rng to avoid RNG advancement. No base files modified.

### 1. spinor_no_global

Replace four attention invocations (prelude/coda StandardGQA and two shared GatedTALA core calls) with a recurrent sequence mixer. Keep all original q/k/v projection weights, GQA grouping, base/stage projections, QK norm, RoPE, and TALA learned output gate. For q,k,v in B,T,H,Dh:
- a_t = sigmoid(k_t), w_t = 1−a_t
- m_t = a_t ⊙ m_(t−1) + w_t ⊙ v_t
- z_t = a_t ⊙ z_(t−1) + w_t
- y_t = 2 sigmoid(q_t) ⊙ m_t / max(z_t,1e−6)

Both states start zero on every call. Mass normalization controls initial attenuation; centered read gate has initial marginal magnitude around one. No pairwise query-key comparison, matrix attention, memory slots or retrieval index; q and k are repurposed elementwise read/retention projections. Past values accumulate via causal recurrence, not content-addressed lookup. FP32 scan arithmetic, no division by cumulative products; clamp mass guards extreme a≈1. Parallel doubling prefix scan is O(T log T) work, not a fused recurrent kernel; core original spinor causal EMA still uses length-T convolution. It is **attention-free Spinor-centered**, not strictly S²-only (retains gated recurrent projections). This preserves weight count and controls parameter allocation much better than dropping attention and enlarging FFN. If complete removal may harm retrieval, the result should expose that rather than claim "zero KV" speedup. Streaming model/cache not implemented.

### 2. spinor_tangent

Original field H, projected state s, damping α, local conv, fixed EMA, projection and normalization stay identical. Original source updates by
u = −.5(s×H) − .75 α(s×(s×H)).
Set r=||s||, p=H−(s·H)s/r². For r>0 and exact arithmetic, the two original vector terms are orthogonal, magnitudes .5r||p|| and .75αr²||p||. Hence u norm equals `r sqrt(.25+(.75αr)^2)||p||`. New update is directly along tangent p with the same magnitude:
s_next = normalize(s + r sqrt(.25+(.75αr)^2) p).
This preserves angle magnitude from s while removing precessional rotation, for r² above the denominator safety clamp (1e−12) and normal finite arithmetic. It does not replace S² normalization with unconstrained Euclidean hidden state, so isolates **torque orientation** not all spherical geometry. Near-zero guards deliberately stabilize the control, exact norm identity conditional. No new parameters, same gate/field/attention graph and processing shapes.

## Compute shape model

Use matched packed sample P465600 processed positions, Q=Σ B L²=90326400, B8, L194 for all 300 batches. Original base shape estimate forward `790848 P +1856 Q =535864627200` FLOPs, excluding scalar ops/normalization and actual optimized causal work (see R8_MATCHED_ARCH_PROTOCOL.md). Geometry tangent keeps all projection, attention and convolution shapes; difference only O(PK) scalar/vector orientation arithmetic (cross products vs norm/dot/sqrt/division), not iso-FLOP at micro-op level.

No-global removes four full attention score/value shapes =1280Q =115617792000 dense-shape FLOPs. Retains original spinor EMA length-L conv shape576Q. Added normalized gated scan for m,z: doubling offsets1,2,4,8,16,32,64,128 at L194, Σ(L−offset)=1297. Two scans×3 scalar combine operations×D80×B8×4 invocations×300 batches≈5976576000 scalar combine ops, before sigmoid/division/concat/mass calculations. Conditional shape sum `790848P +576Q +5976576000 ≈426223411200` (~79.5% of base shape estimate), **not actual compute/throughput prediction**. Current scan has intermediate allocations/backward storage and original spinor EMA remains quadratic by implementation, so whole model is not O(T) training. The hypothetical state per recurrence invocation is m,z each dimension D80 (640 bytes FP32, B1; repeated GQA heads share state in principle but implementation duplicates); complete incremental accounting would need every executed loop, spinor histories/local conv/cache/workspaces, never inferred from these shapes.

## Verified correctness and descriptive CPU probe

Test `test_spinor_geometry.py` SHA256 `b06539dcc54ea1ec2cbf06aefff2629483d6eaaf74b3b19e41f024f183f7a10c`, CPU torch2.7.1: **5/5 in 2.110 sec**:
1. exact registered counts, seed701 state_dict and RNG equality to base.
2. scan vs independent sequential oracle and q/k/v gradients at T1/5/37/194; saturation finite.
3. tangent norm equality and angular magnitude under random radii .25/1/2 (FP64), orthogonality and finite zero-radius gradient.
4. no-global successfully runs with SDPA replaced by an exception.
5. full model B2T194 arbitrary future perturbation, right-pad/truncated prefix equivalence, deterministic repeat after unrelated forwards, all live finite gradients including intervention weights.

Synthetic probe `bench_spinor_geometry.py` (SHA `6b7072f9c52d72d42a576b1ac8e4decd418cec459467ea07eba57245a23265ee`) on CPU6 single thread, random input only, B2, 2 warmup +5 samples, no optimizer/update; aggregate `geometry_cpu_probe.json` SHA `7394b9164f71ab454f8986fe24d96f7c0d547d973873c2eaa4c682dbed918d44`.

| Model | T64 forward / F+B median ms | T194 forward / F+B median ms |
|---|---:|---:|
| Base spinor | 20.38 / 73.34 | 50.34 / 157.74 |
| No global | 21.70 / 75.65 | 39.21 / 150.98 |
| Tangent | 14.79 / 53.85 | 30.98 / 125.57 |

Shared host timing varies; these are descriptive smoke measurements, not controlled performance, training speed, GPU VRAM or efficiency conclusions.

## Screen and decision

Use common trainer fixed packed real-action protocol at 250k seed701 exactly as baseline, 300×8, five restricted action logits, same input and selection digests. No target features/final. Synthetic workflow completion/argument performance separately only if pinned data restored and common gate authorizes; no command execution. Pair each candidate against exact base_v2, compare first-action macro/CE/minority and full baseline references. Geometry contrast meaningful only if matched base and candidate show repeatable difference; null result rules against benefit of rotational direction in this task/scale, not all spinor theory. Removal of pairwise attention succeeds only if quality retained with genuine measured resource gains later; a cheaper operation count alone does not promote. More seeds before scaling. No training conducted by architecture lane.
