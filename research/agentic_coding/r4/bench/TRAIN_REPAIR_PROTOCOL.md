# R4 repair-only training lane

Portable sibling paths r3/r4 or spinor-r3/spinor-r4. Explicit source repair_r4, existing R3 260-byte model builder controls at 250k/500k/1M, fixed 256/512 context. No final reader or code-corpus mixture. This differs from R3 mixed-code or synthetic-workflow experiments.

Initial run preregistration: Transformer, 250k target, seed601, completion_action, B4, T256, 600 optimizer steps, 1 CPU thread, AdamW lr .003, fixed linear warmup then cosine, clip norm1. Completion-only byte CE includes EOS plus equally weighted full-vocab first-action CE. Training samples with replacement by SeedSequence(seed,step,7723), actual sampled index/ID and tensor hash chain, per-action/category, padding, valid, supervised and overlapping auxiliary counts. Weights-only local checkpoint resume reconstructs sampling digest and counts and rejects config/source drift.

After independent reviewer approval of exact source/train hashes, run:

    python train_repair.py       --source repair_r4 --name transformer --target 250000 --seed 601       --objective completion_action --context 256 --batch 4 --steps 600       --threads 1 --decode-count 24 --approval repair_training_approval.json       --out results

Closed-loop dev evaluation occurs only after full training, 24 fixed balanced category-stratified cases, seed4617; reference seed42017, max12 steps, max32 command tokens, same context/step/token limit. Every action is parsed by strict finite host DSL; generated strings not executed. No final access, no real SWE claims. Primary unconditional hidden test pass at submit; exact patch, submit, invalid commands, step/context limit and generation validity plus same-case rule/oracle/random baselines. No code NLL diagnostic in this run.

Checkpoint every 100 steps; --stop-after and --resume with same complete configuration supported. Local weights, sample index sequences and raw task/traces remain local. Report aggregate losses/timings/counts/hash and dev scores only. Actual CPU speed is measured, processed positions include padding, 6*N*positions proxy not actual FLOPs. No direct cross-hardware extrapolation.

Independent review marker schema: approved=true and exact dictionary from approval_payload(data). Source and training hashes are validated in entrypoint and stored in config. Test command:
    python -m unittest -v test_train_repair.py
Six tests: explicit train-only load, deterministic sampler/mask/counts, exact R2-style objective/gradient mask, one-step true model optimizer & weights-only corrupted-digest rejection, approval marker, and pretraining dev SHA declaration without opening raw dev tasks.
