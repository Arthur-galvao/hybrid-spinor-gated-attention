# Corrected attention-preserving tri-cycle H in Arthur's pass-grid NNT

**Source-only 3:1 pair, no training or final access.** The earlier conv-only H adapters are separate historical interpretations, not a faithful corrected LFM tri-cycle. This redesign follows Arthur's clarification that Spinor is an additional representation transformation, not a substitute for local or global attention. The exact approved pass-grid topology remains two full 2×2 NNTs interlinked by previous-pass top mean versus one 2×4 NNT, 8 independent H squares, P2. First run the fixed basic-English canonical baseline and corrected pure tri-cycle; gated training of this pair only after parent decision and pure evidence. Do not add 6/9 or branch variants until that evidence is reviewed.

## Corrected H

Each square is one full independently weighted four-LFM-layer mini cycle (not an LFM conv alone, not an entire tokenized standalone LM):

```
h → causal gated Conv → local gated GQA (SWA16)
  → S²_1 → S²_2 → S²_3
  → causal gated Conv → global gated GQA → unit RMS (grid)
```

The four LFM layers are exact independently constructed `LFM3Block`s from the reviewed reference `lfm3_reference.py`, schedule, K7 convolution, SWA16, head count4 KV1, from the corrected `lfm3_mini.py`. The three native S² transforms and their independent residual scales are exact `SpinorRepresentationUnit(cycles=1, fusion=None)` from `lfm3_mini_spinor_ratios.py`. Each transform has its own distinct learned parameter tensors, and all three execute in sequence. Ratio **3:1 means three Spinor stages per whole four-layer LFM tri-cycle**, not three repeats of a single S² tensor set or per individual LFM decoder. Both explicit attention mixers retained, no outer GQA added in grid. All H weights distinct across squares. Reused only across the same square's two grid passes. This is a small proxy inspired by official mix, not the full LFM3-1.7B architecture/weight reproduction. Independent LFM linear/conv and embedding init normal(.02), separate **full module-name** generator streams (cell paths differ; exact same name/order/init between topologies); native Spinor defaults unchanged as in corrected pure reference.

Reference `lfm_nnt_passgrid.py` supplies exact graph methods (no edits): x reinjected every cell/pass, own previous pass, current lower row, previous same-token lateral messages (+ peer-top previous mean in multi), non-affine unit RMS, fresh zero states. Top mean readout tied to common vocabulary embedding, as in corrected pure mini LFM. Tied output is only one shared V260 matrix, not shared H parameter sets. No additional trainable affine norm after diagram mean. Both topologies same head/tying/D/FFN, seed, parameter shape/order, all same initialization; first pass bitwise equal from zero, second-pass messages differ. Previous conv-only grid/P2 controls were different H, untied embedding; comparisons to them are bundles, not a pure topology ablation.

## Exact capacity tradeoff

At V260 word-level, D must be a multiple of16 for attention head and partial RoPE divisibility. Exact actual model counts:

| Candidate | H | D | FFN hidden | Trainable params | H forwards | Conv / SWA / global | Spinor calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| nnt_tricycle_single_3to1 |8|32|25|250056|16|32 /16 /16|48|
| nnt_tricycle_multi_3to1 |8|32|25|250056|16|32 /16 /16|48|

Each H: conv layers 6,848 params each, SWA and full attention decoder layers 5,232 each, SpinorRepresentationUnit 6,057 = sum30,217; 8×30,217 +260×32 tied embedding8,320 = **250,056**. Three independent transforms per H ×8 =24 distinct transform tensor sets; 2 passes =48 actual calls/sample. Across both passes four-layer LFM cycle 16 invocations ×4=64 LFM layer calls (32 conv,16 local,16 global), tested with actual module hooks. Do not equate one macro call to a single decoder layer.

Parameter-only meta feasibility for 8 independent H with min hidden1, same local/global and three transforms:

| D | Minimum params | Calibrated FFN hidden | Params at that width | I/D |
|---:|---:|---:|---:|---:|
|16|54,136|129|250,744|8.06|
|32|176,328|25|250,056|0.78|
|48|390,696|infeasible|—|—|

D32 chosen to retain wider token/state/attention representation and be closer than D16 to official FFN expansion3.75. **I=25 is narrower than D=32**; it is a material capacity-allocation tradeoff required by eight independent full H cells at tiny budget. Pure corrected tri-cycle has much larger D/FFN and is not a matched topology control for this grid. D48 impossible even width1; scaling, sharing H weights, reducing attention layers or shrinking to fewer than8 cells would be a different experiment, not the requested same-grid pair. No hidden independence violation. No model trained at D16/48 count-only alternatives. Actual LFM local attention reference uses explicit causal masks, not a proven sparse/linear-time kernel; global attention retained throughout. CPU cost especially 64 LFM calls + 48 spinor calls per example batch, same params across topology but graph messages differ. Basic word-level context64 (actual train max27, dev max37) allows local-window16 behavior beyond window to be probed without byte overhead. Do not infer real long-context efficiency or VRAM reduction from width/counts.

Source-only model adapter `build_model(name,260,250000,max_seq_len)` returns [B,T,260] logits and configuration. Tests check exact param totals and formula, bitwise same initialized tensors and independent H/transform storage, named LFM streams distinct between cells, actual operator execution counts and all learned tensors have finite nonzero gradients, causal suffix/prefix/reset/batch isolation beyond local window, topology first-pass equality then second divergence, tied top mean. `OMP_NUM_THREADS=1 python -m unittest -v test_lfm3_tricycle_passgrid.py`.

Future corrected 6/9 serial cycles could reuse same three distinct transform sets across 2/3 cycles **within H**, giving 96/144 executed Spinor stages and same64 LFM layer calls per forward; corrected parallel branch could use fixed rotated shared transform sequences, consensus-vs-mean separately exact matched. Not enabled now; only extend after basic baseline/pure results and independent source/fit gates. No final generation, new data, optimizer step, or model fit in this lane.
