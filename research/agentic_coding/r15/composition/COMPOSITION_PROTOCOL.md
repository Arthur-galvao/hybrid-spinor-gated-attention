# R15 single calibrated final-answer-only composition diagnostic

Arthur clarified anchors are **emitted intermediate reasoning tokens**. This task emits only one canonical final state ID; no CoT/intermediate targets, no prompt-token CE, no hidden answer injection. Both compared models use identical final-answer-only supervision. State persistence is architecture-internal, not grounds to infer chain-of-thought or semantic reasoning. This is a finite synthetic composition test, not general English/coding/HexODE reproduction. No model fit or final evaluation in data preparation.

## Task and exact data

Eight state symbols IDs0–7, five fixed abstract noncommuting derangement permutations (`alpha`–`epsilon`, IDs8–12), marker tokens13–16, BOS257, fixed V260. Given initial state s and ordered op tokens o1…od, target (o_d(\cdots o_2(o_1(s)))), one state symbol. No extra answer token, no mapping table or intermediate state in prompt; one state ID visible is initial state, which can coincidentally equal final state under a composite fixed point, so copy-start baseline is reported. Model sees only `prompt_tokens`, train target loss only `target_id`. Extra fields `ops`, `group_id`, `start_id`, `tier`, `choices` are metadata/evaluation only. Candidate choices all8 fixed state IDs, no candidate-conditioned input. Full-vocabulary CE and free V260 argmax exact distinct from restricted state8 accuracy. Chance uniform among8 12.5% (not claim raw260 random chance); output outside allowed8 should count wrong. No trained CoT before final. Total B12/T32/600 fixed trainer gate, 7,200 answer labels; all train depth×state pools nonempty. No alternative task/extra fitting.

Fixed RNG seeds150021 (permutations),150022 (chain split),150023 (row order); five pairwise noncommuting derangements verified, exact definition in source/aggregate. All eight initial states for every ordered operation chain, permutations ensure all eight target classes equally frequent in every group and depth. Train depth1–3. Select heldout2/3 pairs of adjacent swapped nonidentical ops that give different full functions; disjoint exact chains and **full mapping signatures over all eight state inputs** across train and heldout, exclude any residual train chain with colliding heldout function (zero removals beyond selected groups in this seed). Depth4 wholly absent train and heldout mappings disjoint from both train and dev2/3. No final route or reserved materialization. Max10 prompt tokens. No duplicate prompt or group ID across train/dev.

| Split/depth | Op-chain groups | Rows | Whole-function overlap with train |
|---|---:|---:|---:|
| Train 1 |5|40|—|
| Train 2 |17|136|—|
| Train 3 |101|808|—|
| Dev easy 1 |5|40|5 (intentional known one-hop with alternate marker order)|
| Dev heldout 2 |8|64|0|
| Dev heldout 3 |24|192|0|
| Dev unseen 4 |24|192|0|

123 train groups have 123 distinct composite functions. All 56 heldout non-easy dev functions distinct from train and each other. Easy depth1 uses alternate prompt placement of moves/start markers, so tests surface-form transfer of known operation only, **not** hidden composition. Do not rank all architecture learning by easy1 alone; this tier could fail due new marker order rather than missing primitive mapping. Full train direct one-hop labels teach complete state transitions, so oracle information is sufficient: no underdetermined or hidden-rule task.

## Strong simple calibration, not a weak chance-only benchmark

All non-oracle shortcuts computed from training labels, fixed tie by lowest state ID, no dev fitting. The learned one-hop transition table uses all40 depth1 train examples and iterates in prompt order for the reference oracle (100% on all dev); this demonstrates sufficient information and computable solution, not a neural empirical result. Train majority always12.5% due perfect balance; copy-start, first/last-op only use learned atomic mapping, bag lookup counts `(start, multiset)` with train majority fallback. Canonical sorted composition actually iterates learned atomic functions but in sorted rather than provided order (strong no-order shortcut). Ordered edit nearest retrieves nearest train op chain for same start by Levenshtein distance, tie counts. This helps distinguish actual composition from retrieval or last-operation heuristics.

| Tier | Majority | Copy-start | Last-op | Bag lookup | Sorted order | Ordered nearest | Iterative oracle |
|---|---:|---:|---:|---:|---:|---:|---:|
| Easy1 n40 |5|0|40|40|40|40|40|
| Heldout2 n64 |8|12|0|8|37|0|64|
| Heldout3 n192 |24|18|29|30|50|8|192|
| Unseen4 n192 |24|30|21|24|49|0|192|

A model exceeding12.5% alone is not evidence of ordered reasoning: sorted canonical order gives **57.8%, 26.0%, 25.5%** on depths2,3,4. Report order-sensitive evaluation: same start and op multiset, differing provided order and target, both predictions correct required. There are 27/83/80 such different-target pairs across heldout2/3/4. Order-invariant bag/sorted baselines cannot solve both (0), learned iterative oracle solves all. Some pairs share chain groups/rows, so counts are descriptive not independent statistical trials; aggregate only, no item outputs. Report per depth, paired both-correct, full-vocab vs restricted, CE and actual training/supervised positions. On heldout tiers, stronger ordered-composition evidence would beat no-order shortcut, improve both order pair success and depth ladder, not merely memorize train functions or pass easy1. Depth4 tests longer sequential compositions after training1–3. A near-chance floor or all-perfect ceiling is not rankable; no difficulty adjustment after seeing scores. One pair/seed not generalizable. No architecture fit without independent source/data/trainer gate and parent.

## Reproduction and scope

`python prepare_composition.py --out /path/to/local-data` generates only train.jsonl,dev.jsonl,vocab.json,stats.json. `COMPOSITION_DATA=/path/to/local-data python -m unittest -v test_prepare_composition.py` checks deterministic permutations, exact group/chain/function separation, prompt contains one state/no intermediates, full state/target balance, independent train-derived oracle, no-order pair impossibility, exact local file hashes and aggregate consistency. 5/5 offline tests passed. `composition_stats.json` is byte-identical local stats.json, including exact file digests, chain mapping audit and all baseline counts. Publication stage source/test/protocol/aggregate only; no raw records, model weights, raw predictions or final data. This is the sole minimal final-answer composition task approved; no JEPA, extra test family or additional training protocol in data lane.
