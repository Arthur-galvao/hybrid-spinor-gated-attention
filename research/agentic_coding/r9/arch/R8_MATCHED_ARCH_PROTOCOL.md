# R8 packed neural action-only architecture contrast — preregistration, no training

**Proposed first matched ~250k pair; no run authorized by this document.** Parent asked architecture design/protocol only; trainer owner is separate, actual runs require gate. Published source pin `045d4a5a1ac602574b060272fac8ce5244d130ea` and upstream `4380e39a1a0fb084e73ba3581a5e90a83f515098`. Use exact published R1 model classes, not new architecture code.

## Why this pair rather than another mechanism

R1 21 training runs found lower NLL for Spinor variants, but all 0/24 greedy exact and no robust architecture winner. R2 completion/action loss improved easy synthetic proxy but did not transfer to real repair trajectories (majority macro20%); frequency weighting and balanced sampling were insufficient by themselves. R3 base_v2 Spinor vs Transformer had modest action/code NLL gains but worse completion NLL and equal3/24 exact; size ladder improved action and CE but exact nonmonotonic. R4 synthetic repair/scaffold results were weak; known pointer improved arguments. R5 dense pointer-copy robustly improved synthetic argument grounding but not real-trajectory action selection; copy mechanism irrelevant to the present **five-class action-only** objective. R6 positive kernel memory hurt exact arguments and is not promoted. Thus R8 first tests a **simple, previously validated base Spinor** against exact strongest original loop-gated Transformer on the *same new packed visible context*, instead of combining geometric gates, pointer, selective memory, modified objective or corpus.

R7 real matched neural T256→T512 macro32.01%→42.61%, raw33.93%→40.38% but more than doubled processed positions. R8 fixed packed TFIDF on exactly matched 837 dev records: macro49.63% vs native25630.52% and native51245.72%, raw45.28% still below majority54.60%. Input packing is a useful high-ROI representation candidate, not neural evidence. TFIDF additionally scrubs visible role ID/metadata and uses fixed feature construction, so reference is descriptive rather than a neural architecture match.

## Frozen matched pair

| Model (exact R1 API name) | Unique params | Hidden | Loops | Spin K | Expert width |
|---|---:|---:|---:|---:|---:|
| transformer (loop_gated) | 249681 | 80 | 2 | 0 | 61 |
| spinor (base_v2 TALA) | 249692 | 80 | 2 | 16 | 109 |

Use `build_model(name,260,target_params=250000,max_seq_len=256)`. Counts were verified in earlier seeded exact-source model tests and published R1 artifact; re-assert actual count, source hashes, shape and initialization digest in reconstructed environment before training. Cross-family state-dict shapes differ by definition, so same seed/data is matched protocol, not same tensor initialization. Same untied vocab embeddings/heads, MoE four experts with top2 output gating but actual all-expert dense matmul. Registered counts differ by only 11 (~0.0044%). Architecture difference is bundle (spinors plus TALA core instead of Transformer GQA/FFN core), not a single factor proving spherical geometry.

**Optional, not in first run:** `spinor_gated` 250325 parameters, D80/K16/loops2/expert108, four-cell selective update/readout added, previously strongest calibrated MQAR. Only consider as a separately preregistered ablation vs base and fixed Transformer if base result justifies additional cell-state complexity. R1 code/agentic proxy did not establish its superiority, so do not train it now. No pointer, SWA, BPE, LR sweep, final selection, or scaling in first pair.

## Objective, fixed packing and draw order

Use exact independently audited R8 `pack_visible_context.py` pure policy (SHA256 `068b34c882fc185714e6a0e7e7e282a25d01e73e2da68a90e2b5ea81060a7960`), source approval/data gates as already reconstructed. Each packed record comes only from visible T512 prompt and native T256 visible-byte cap `min(206, native visible bytes)`, not completion target length or current action. Fixed issue head, latest visible A and O, aliases preserving linkage, observation tail. Do not modify/select packing from dev outcome. Exact alignment keys sorted as R7 and used only for sample selection/digest; no IDs, repository metadata, target text, completion, current command, gold action features, hidden traces or future data fed into neural tokens. Label class used only for train sampling and CE/eval. Input is BOS + packed UTF-8 prompt bytes; PAD dynamically to longest actual visible prefix per batch, gather each last *true* byte, then select logits [R,W,T,S,O]. Full 260 LM-head logits computed internally by unchanged model; classification CE on five logits, no code, pointer, argument or full-vocab CE. Report restricted macro/raw and per-class confusion, CE and minority counts. No unrestricted generation/repair claim.

Exact R7 recipe: seed701, train-only balanced draws (each 5-draw shuffled class permutation, uniformly sampled with replacement within class), 300 updates × 8 examples, same AdamW .003, (.9,.95), wd .01, clipping1, inherited cosine/LR schedule, fixed dev checkpoints100/200/300, single CPU thread fixed affinity if feasible. 3348 train/837 dev aligned; class counts and dataset pins match R7. Model outputs causal/pad invariance required on both types before training. Distinct architecture config/source/init digest pinned before approval. No retuning or final.

Independent NumPy train-only sampler replay (read two pinned train JSONL only; use audited pure packing, no torch training):

| Steps | Visible positions | Processed positions | Padding | Unique sampled | Selection digest | Packed input digest |
|---:|---:|---:|---:|---:|---|---|
|100|132940|155200|22260|648|c27d724cb59701f7a4e058c3b5d299d1ece56e0ce07085183c9bbd1b89825586|5a2a0a33f5a8af5914d8b8f5a775cb2bb075b028a9823abd5811d7a4dee53f83|
|200|264606|310400|45794|1094|e3971b6021f9095490e21f432002b45f3e0e38d49c2b771774cc15a1c7887caa|c0bda7f4b877e4cfac3a543beef78041f5b2d84fdf6b243651d16b49ee5718c4|
|300|398487|465600|67113|1426|e33bce95929f302b17fe30d095d0358466ad4c32c4b3f592b6b7591d3e54af68|a94abcb547fd318075e2aa7d07a48789e4ec4c5c2f22af19337dcdc088f92605|

2400 labels, 480/class. **Packed visible positions lower than native256 (398487 vs457108) but processed positions identical465600** under this fixed batch order because max padded length is194 in all 300 batches. Therefore do not claim reduced neural compute compared with native256; a length-aware batch order would be a different experiment and must not change now. Squared input shape sum `Q=Σ_batches B L²=90,326,400`, useful for approximate compute accounting. No original text/IDs exported.

## Conditional compute model (not timing or exact FLOPs)

Define P=465600 processed positions; Q=90326400. Count two FLOPs per MAC; all dense expert matmuls included, ignore normalization/nonlinearities/cross/softmax/routing topk/backward/optimizer/kernel details. Model executes all full causal attention (even though attention may optimize triangular work), and spinor EMA is implemented as length-T depthwise convolution, not a fused O(T) scan.

Transformer d80:
- pre/coda two standard GQA projection-weight MAC per token 2×19200; 4 gated attention calls per two core loops ×25600; total140800 MAC →281600 FLOPs/position.
- 4 expert FFN calls, each 3×4×80×61 MAC; total234240 MAC→468480 FLOPs/position; router1280 MAC→2560 FLOPs/position.
- LM head 80×260 MAC→41600 FLOPs/position.
- 6 attention calls, dense QK+AV shape 4D each per Q, total1920Q.
- Shape estimate forward `794240 P + 1920 Q = 543,224,832,000` floating ops.

Spinor base d80 K16:
- pre/coda standard GQA projection weight MAC38400; two GatedTALA calls×23680 MAC (d_base16/d_stage8), shared base projection1280 MAC; total87040 MAC→174080 FLOPs/position.
- six spinor layer calls, four projections total10DK MAC each →153600 FLOPs/position.
- two expert FFN calls, each3×4×80×109 MAC; total209280 MAC→418560 FLOPs/position; router640 MAC→1280 FLOPs/position.
- LM head41600 FLOPs/position.
- six local depthwise kernel3 conv calls ≈1728P; six EMA length-T conv calls ≈576Q; 4 full attention calls ≈1280Q.
- Shape estimate forward `790848 P + 1856 Q = 535,864,627,200` floating ops.

These estimates are about 1.35% apart at this P,Q, but omit spinor cross/normalization/decay math, SDPA implementation and actual padding kernel behavior; no timing/efficiency inference. 6N×P coarse proxy Transformer697,508,841,600 vs Spinor697,539,571,200, nearly identical but NOT measured training FLOPs or equality of execution. Actual CPU timing/RSS descriptive under shared resources; no GPU/inference-cache/speed claims.

## Predeclared decision gate

Compare at fixed terminal300 equal examples/processed positions and nearly identical parameter counts. Strong classical packed benchmark macro49.63% (different scrub feature route) and majority raw54.60% are references, not pure neural parity. Engineering threshold for considering architecture promotion: +3pp macro relative to matched Transformer with improved aggregate minority correctness and at least two minority action recalls; raw decline ≤2pp and restricted CE no material deterioration. This is a practical screen, not statistical significance. If neither neural arm improves on strong classical reference, investigate representation/training before scaling. Even if one does, replicate with new fixed seed(s) and trajectory/repository-aware uncertainty before claiming robust improvement or changing scale. Action-only restricted metric is not unrestricted tool correctness; later require independently heldout complete argument/repair evaluation. No final usage, no architecture winner claim from this single dev pair.

Implementation owner should use current exact model and frozen R7 utilities with a minimal packed-record loader diff; do not rewrite core model. Independent review and matching digest/count gate before executing. Local checkpoints/weights and raw records not published.
