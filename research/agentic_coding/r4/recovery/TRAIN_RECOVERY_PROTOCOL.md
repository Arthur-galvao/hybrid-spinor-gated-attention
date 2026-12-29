# Matched R4 recovery-mixture training (separate source)

Frozen clean trainer and data remain unchanged. Separate source repair_r4_recovery with original 6,400 clean examples + 6,400 corrective examples. Model/loss/initialization/LR/sampler/context/steps match seed601 clean baseline. New train content/draws differ, not an architecture effect.

Preregistered: Transformer target250k (actual249,681 expected), seed601, completion+action full-vocab loss, 600 AdamW steps, B4/T256, thread1, same warmup/cosine .003 and norm clip, no code mixture. Same fixed24 DEV closed-loop cases after full training only, category-stratified seed4617, baseline seed42017, unrestricted 12 steps/32 command bytes. No final. optionally evaluate constrained inference later as a separate arm; do not conflate both interventions.

Expected dry sampler digest d7f45f14353e2bcba1a256cbeed091cdedeeacc40ff45736cbe3dee9c13f2b04; 2,400 draws (1,202 clean, 1,198 recovery), 2,205 unique, 614,400 processed positions exact match, 227,757 valid, 21,100 supervised completion vs clean21,120 (-0.095%), 2,400 auxiliary action terms, 386,643 padding. Compare actual counts against prospective_seed601_digest.json. Different relevant context lengths and examples mean this is matched processed-position budget, not identical training data/FLOPs.

Require local independent approval pins new generator/trainer+array+JSONL/stats SHA, original train lineage + original dev expected hash and declaration aggregate, frozen clean trainer and R3 model sources. Dev raw tasks opened only after full training. Recheck approval/source/origin/dev declaration before and after dev evaluation, verify actual loaded dev hashes. Local weights-only checkpoint with deterministic reconstructed sampler/digest/counts and no overwrite. No raw tasks, predictions or weights publish.

After independent approval:
    python -u train_recovery.py       --source repair_r4_recovery --name transformer --target 250000 --seed 601       --objective completion_action --context 256 --batch 4 --steps 600       --threads 1 --decode-count 24 --approval recovery_training_approval.json       --out results-s601-recovery

Tests: python -m unittest -v test_train_recovery.py. Five mock tests passed (mask/CE/gradient, deterministic count/digest, weights-only tamper detection using mock tensors, source/origin/approval and dev declaration-only, same LR). No actual optimizer/model training performed in these tests.
