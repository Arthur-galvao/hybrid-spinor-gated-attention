# Image-corrected NNT pass-grid topology screening

**Status:** architecture-only implementation, user confirmed 2 interconnected 2×2 grids versus one 2×4 grid. No fits before the pure ratio model fits finish and independent common-task gates. This replaces the earlier mistaken `lfm_nnt_grid.py` mini-node interpretation, which is **untrained** and must not be included as the user's intended topology.

## Diagram fidelity

One square is **one H hybrid macrocell** (not a mini-NNT with two internal H stacks). Each H has its own Spinor/LFM weight tensors; the same tensor set is reused across its *passes*, never across distinct squares. H is exactly the already-reviewed pure macroblock (`lfm_spinor.py` SHA40093a79…e41d5b; `lfm3_reference.py` SHAb7a08889…f23c): r native causal S² Spinor stages sharing the H-local Spinor weights and residual scale, then one LFM3-inspired causal K7 conv/SwiGLU decoder. This is the verified dominant conv primitive, **not** the full official LFM3-1.7B architecture or pretrained weights. r=3,6,9 counts Spinor executions per one LFM conv decoder. Official full/sliding-attention layers not included. No additional outer GQA in this corrected design.

Both topologies use **eight** independently weighted H cells, row0 bottom and row1 top, four columns, and two passes P=2. Global index `j=4r+c` fixes parameter initialization/storage order across all variants. Every token has one D-dimensional hidden state per square; these are per-token causal features and not whole LM weight copies. Input x is shared embedding h_x[t] injected into **every** square on **every** pass. Initial cell states zero, fresh each forward, no cross-example state. Cell updates are bottom-up within a pass, lower neighbor uses current-pass value, while own previous-pass state and lateral/peer messages use prior-pass values. This is a fixed causal interpretation of the user's image (explicit scheduling rather than ambiguous same-pass cyclic equations).

```
          MULTI NNT (two full grids)           SINGLE NNT (one larger grid)
                mean top    mean top                      mean top
                 ↑  ↑        ↑  ↑                         ↑ ↑ ↑ ↑
               H4 ↔ H5  ⇄  H6 ↔ H7                      H4↔H5↔H6↔H7
                ↑    ↑      ↑    ↑                       ↑  ↑  ↑  ↑
               H0 ↔ H1     H2 ↔ H3                      H0↔H1↔H2↔H3
                ↑    ↑      ↑    ↑                       ↑  ↑  ↑  ↑
                     shared x                                shared x
            peer top readout ⇄ on previous pass      direct cross-middle-cell lateral edge
```

The final output is the mean of top cells H4,H5,H6,H7; in the multi case this equals mean of both individual full NNT top readouts (same group sizes). One shared output head maps this feature to V260. No learned readout weights, no outer attention, no additional trainable messaging. Two full grids in the multi case actually communicate: each cell receives its one within-grid lateral prior-pass neighbor and peer grid's **previous-pass top mean** as a virtual neighbor. The single 2×4 has direct prior-pass lateral edges including the middle seam. The sum of common components and normalization are identical; mean of available message components creates parameter-neutral graph contrast rather than unbounded neighbor-count scaling. Multi is *hierarchical peer-readout messaging*, not isolated models averaged only at the output. At pass1 all previous states/messages zero, both topologies are bitwise identical at identical initialization. Topological difference appears from pass2; tested with forward states and actual messages. Unit RMS is non-affine, with epsilon1e−6 keeps zero finite, not an independent learnable weight array.

Mathematically for cell j at row r column c, with independent H_j and shared input e[t],

```
s_j^(0)(t)=0
m_j^(p-1)(t)=mean(prior lateral neighbors [and peer-top-mean if multi])
b_j^p(t)=s_{j-4}^p(t) for top row else 0
s_j^p(t)=RMS_unit(H_j(e(t) + b_j^p(t) + s_j^(p-1)(t) + m_j^(p-1)(t)))
logits(t)=W_head mean_{j=4..7}s_j^(P)(t)
```

All operations other than H's own causal sequence mixers are same-token; bottom-up depth traversal plus prior-pass state implies causality by induction. No direct dependence on future output/test/target, no cycles within same pass, no cross-batch mixing. Since inputs are e[t] added every pass, the two-pass network need not preserve raw identity unaltered through every H. The exact message schedule (horizontal local graph plus peer summary) and fixed P2 are explicit small-scale experimental simplifications of visual topology. Grid visual fidelity is not a claim of implementation of another external neural network paper.

## Exact matching / protocol

Variants `nnt_passgrid_{single,multi}_{3,6,9}to1` use D40, K8, LFM FFN hidden154, exactly **249,992** trainable parameters each (8 independent H ×28,649 =229,192 plus20,800 embedding/head). No difference in parameter shape/order, same seeded tensor initialization across all six; only ratios (executed depth) or message graph differ. For all models 16 macrocell invocations per forward: 48/96/144 Spinor executions respectively and16 LFM executions. 8 unique macrocell parameter tensors sets, reused only across P2 or within shared Spinor recurrence depth. Model tests confirm actual module hook counts, no storage sharing between distinct H cells. Important: number of trainable params and processed token budget matched; actual FLOPs differ by ratio, not claimed iso-compute. At same ratio, graph message cost differs slightly but core module execution matched. Compare multi vs single within each ratio and depth ratios within each topology. Shared CPU wall/RSS descriptive only. No extrapolation to 9×9 graph or hardware throughput. Real model action-only s701 and workflow+code s401 are separate common task protocols, not one combined score. No new training data or final access in this source lane.

Tests: `OMP_NUM_THREADS=1 python -m unittest -v test_lfm_nnt_passgrid.py` independently checks exact params/identical init, storage, causal suffix/length prefix and reset, finite and all live gradients, actual hook counts, unit RMS and explicit graph equations with identity cells, equal first-pass and divergent second-pass under actual H, mean top readout. Random shape feasibility `probe_lfm_nnt_passgrid_cpu.py` runs each topology/ratio/context in fresh CPU process, no optimizer/fit/corpus. Reviewer approval of exact model source does not authorize fit alone.
