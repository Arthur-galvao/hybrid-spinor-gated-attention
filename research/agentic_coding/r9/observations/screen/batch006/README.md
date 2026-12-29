# R9 incremental batch 006 — completed pure GDN and matched hybrid GDN pair

All three newly completed exact reviewed common-task terminals post-source/data/marker rechecked. Source architecture standalone 249968 params, two independent scalar gated delta memory blocks and dense SwiGLU, no Spinor/TALA/global attention; simplified CPU reference, not official GDN benchmark. No final or scale.

Standalone GDN restricted real macro44.956%, raw43.130%, minority132/380, CE1.22760; synthetic workflow+code code NLL2.22601, action82.875%, completion CE0.39706, joint/full exact4/24. Compared to canonical Transformer code2.32495/action74.5/CE.41857/exact3, promising mixed diagnostic. Compared to packed Transformer real macro41.338/raw44.683/minority112/CE1.20444, macro/minority better but raw/CE not uniformly better. Small one-seed exact subset, no architecture promotion before unseen scores.

Matched hybrid GDN decoupled/tied (both249789 and identical initial weights): decoupled real macro43.785/raw39.427/minority126/CE1.23724 vs tied43.697/38.232/133/1.27465. Workflow decoupled code2.23059/action87.625%/CE.43198/full exact1 vs tied2.24860/84.125%/.44541/exact1. Small action/CE benefit but no exact improvement, tied minority higher. No decisive mechanism advantage.

Shared-host durations are descriptive (sequential recurrent references expensive); no GPU or production speed claim. No raw records, generated commands, individual semantic bits, checkpoint/loss/timing traces, weights or approval files published. Final small architecture ranking pending unseen frozen semantic evaluation.
