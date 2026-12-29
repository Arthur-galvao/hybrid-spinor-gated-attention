# R8 actual neural visible-prefix packing, matched seed701

Fixed predeclared pack transformation from T512 visible bytes only, capped by each matched native T256 visible byte length (max206); issue head, latest prior A command head and O observation tail, compact prior-role IDs, chronological order, no current target/label or future state in features. Exact approved pure pack source SHA068b34c882fc185714e6a0e7e7e282a25d01e73e2da68a90e2b5ea81060a7960, current neural wrapper3b6ba4ec708e9608a88ac664257d4fb32c0a37d30a39dedf35086c864985a0b3. Restored byte-identical R7 model/trainer/data/source from published commit045d4a5a1ac602574b060272fac8ce5244d130ea and same CPU Torch2.7.1+cpu. Original classical/reconstructed markers not used as neural authorization; separate neural reviewer approval verified, terminal post-recheck true.

249681 params, same initialization dd0176c5ff0a5cb37fe29687e3815d6357b51ea7639c6841b0c3e1a7544b96c5, seed701, 300 steps B8, AdamW and R7 LR schedule, exact same deterministic train label order/2400 labels/480 per class,1426 unique, selection digest e33bce95929f302b17fe30d095d0358466ad4c32c4b3f592b6b7591d3e54af68. Same matched3348/837 records, dynamic right padding and true last visible prompt gather, restricted five-class CE only. No code/argument objective, no full-vocabulary generation, no actual repair, no command execution or final split access. Context arms compare the same model/examples/updates, not equal input positions between 256 and 512.

| Terminal metric | R7 native256 | R7 native512 | R8 packed256 |
|---|---:|---:|---:|
| Macro action |32.012%|42.606%|41.338%|
| Raw action |33.931%|40.382%|44.683%|
| Minority correct /380 |98|127|112|
| Restricted CE |1.45385|1.27790|1.20444|
| Visible positions (train) |457108|1058628|398487|
| Processed incl padding |465600|1080000|465600|

Packed vs native256: macro+9.326pp, raw+10.753pp, minority+14, CE−17.16%, **same processed positions** despite 12.8% fewer visible positions. Packed vs long512: macro−1.268pp, raw+4.30pp, minority−15, CE lower; packed uses43.1% as many processed positions as T512. Dynamic batch max remains194, so no compute saving vs native256 under this implementation; no GPU or wall-speed claim.

Packed class recalls R57.33%, W36.02%, T26.79%, S76.47%, O10.08%; other-action class worsens vs native256. Majority raw54.60%, macro20%. Prior fixed TFIDF packing macro49.63/raw45.28 remains stronger on macro; different classifier, not model parity.

Positive matched-position context packing diagnostic. One seed; further independent replication and code/semantic trials needed. This is **not** an unrestricted agentic-coding result.
