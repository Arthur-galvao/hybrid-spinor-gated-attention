# R4 matched scrambled pointer negative control

Use exact frozen R5 pointer implementation f474fdc05cc3f778dbbba16603244c58f506c0aaced7b8dd3a4555054bad6f78. Copy and scrambled modes share query/key projections, mixture gate, rank8, parameter count249122, and seed601 bitwise-identical initial state; scrambled mode maps source byte identities through the fixed bijection (197*x+101)%256. It preserves copy mechanism structure/compute and capacity while disrupting identity copying, and may learn the permutation. This is not vanilla no-copy and not a novelty claim.

Both modes use the **same clean R4 oracle records**, seed601 deterministic sampler, 600 steps B4/T256, completion+action full-vocab CE, same LR/norm clip, single CPU thread, no recovery mix. Exact digest 0f5729ae98c5c4a040d88c9d033f2a5e474cf887efdccffa6a2017cc2e5bca04 and all sampled counts identical to frozen vanilla and copy arms (2009 unique draws,614400 processed positions,21120 completion +2400 aux). Identical expected parameter count and init verified by independent tests; no new model training before reviewer approval.

Exact same fixed24 DEV closed-loop case set, seed4617, baseline seed42017, context256/12 steps/32 token budget, unrestricted generation. Compare hidden pass, patch exact, invalid commands, generation validity, steps/tests, submit, category (op vs constant) and same-case random/rule baselines. No final and no per-case pairing inference without raw paired outcomes. Same architecture compute topology and parameter count for copy vs scrambled; actual hardware timing measured.

Freeze/pin both earlier aggregate reports, original clean trainer, pointer-copy trainer, R5 pointer implementation, actual R1 base/upstream and existing R3 controls, original train data and declared dev hash/stats. Local independent approval marker required, no raw prompts, weights or marker publication.

Approved command:
    python -u train_scrambled_pointer_repair.py       --source repair_r4 --name transformer_pointer_scrambled --target 250000 --seed 601       --objective completion_action --context 256 --batch 4 --steps 600 --threads 1       --decode-count 24 --approval scrambled_pointer_approval.json       --baseline-report LOCAL_CLEAN_REPORT --copy-report LOCAL_COPY_REPORT       --out results-s601-scrambled

5/5 tests pass: bitwise identical initialized copy/scrambled state, normalized finite and causal, different mode outputs; exact whole dry sampler match, full-vocab loss/masks, prior/source/approval pins, fixed protocol rejection. No model optimizer/training performed by tests.
