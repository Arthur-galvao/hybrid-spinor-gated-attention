# R4 seed602 copy/scrambled replication

Preregistered fixed replication of seed601 result (copy12/24 vs scrambled0/24; equal pointer parameter count/initialization/data, known copy identity mechanism). No retuning. New independent training seed602 changes initialization and sampled draws jointly; same train corpus, same sampled tensor sequence within copy/scrambled replication pair, same evaluation cases as seed601.

Both modes rank8, 249122 parameters, same frozen R5 implementation f474fd...; bitwise equal initialized state under seed602 verified. 600/B4/T256, completion+full-vocab action CE, same lr .003/AdamW/warmup/cosine/norm clip, CPU4 thread1 sequential. Clean original train oracle records only, no recovery, no code mixture. Expected prospective digest 8f87ed205e03e91a62f6517cb72b8776fdc4d2e924195c7ba4d4dc526aa5a539; 2400 draws/2000 unique, 614400 processed positions, valid198407, completion21447 +2400 auxiliary, padding415993. Guard actual exact counts and digest; same processed budget across seeds but different supervised bytes due different sampling.

Same fixed24 DEV closed-loop cases/context256/max12 steps/max32 command tokens, category stratification seed4617/baseline seed42017; unrestricted byte greedy. Same prior matched baseline results verified. No final tasks, no per-task output or paired statistical claims. Compare hidden-test pass/exact patch, categories op/k, invalid commands, syntactic validity, submit, tests, steps, local CPU timing; report descriptive cross-seed robustness and both independent training runs. Known pointer-copy mechanism, not new by itself, no real coding claim or speedup inference.

Mandatory local reviewer approval pins source and original R5/R4 sources, all three seed601 aggregate reports, original clean train/provenance, expected dev declaration hashes and prospective seed602 dry manifest. No marker or local weights/raw data publish.

Approved commands (sequential CPU4, same options except name):
    python -u train_seed602_pointer_replication.py       --source repair_r4 --name transformer_pointer_copy --seed 602       --target 250000 --context 256 --batch 4 --steps 600 --threads 1       --objective completion_action --decode-count 24       --approval seed602_replication_approval.json       --baseline-report LOCAL_CLEAN601_REPORT --copy-report LOCAL_COPY601_REPORT       --scrambled-report LOCAL_SCRAMBLED601_REPORT --out results-s602-replication

Repeat with --name transformer_pointer_scrambled. Distinct run directories; no overwrite. Four mock/dry/init-only tests pass; no actual optimizer updates in tests.
