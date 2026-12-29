# HexODE-inspired state routing — two actual matched TinyStories fits

User-requested inspiration from official public HexODE revision e62e94ab0b183ff630d902e62c436748659ec076, monograph ExactXAXB vs RuleB. This is not reproduction of board/solver/model weights. Both250096 exact seed912 initial weights shared with corrected ratio3, same frozen TinyStories614400 ASCII next-byte labels/draws/val,1200 updates B8/T64. Two passes local causal Conv+SWA and global Conv+GQA, initial three native Spinor representation transforms once, bounded per-token RMS state and damping .5. Separate retains local A→A and global B→B; overwrite replaces previous local A input by B. Both have coupled global update, do not label as coupled vs uncoupled. Both execute exact same graph/shape/params except state routing. Bounded RMS does not imply contractivity/stability or confidence.

|Arm|BPC ↓|Byte correct/15360|Word exact/128|CPU s descriptive|
|---|---:|---:|---:|---:|
|Separate A/B|1.866359|9378|18|189.51|
|Overwrite B→A|1.861449|9369|15|190.48|
|Prior corrected3:1|1.882345|9260|17|174.35|

Both improve observed BPC over earlier single-pass corrected3:1 (architecture bundle differs: placement, two passes and recurrence, so no isolated causal routing attribution vs prior). Within exact matched pair overwrite lower BPC0.26%, separate+9 byte correct and+3 lexical words. Mixed small differences, one seed, no strong isolated route advantage; not infer general stability or capability. Word lexical literal continuation not semantic correctness. CPU times descriptive; no GPU or iso-FLOP. Next merged serial9 vs parallel3×3 consensus user-requested pair with identical separated-state downstream is separate experiment; no mean third or JEPA/final/scale.
