# R4 isolated clean-data pointer-copy pilot

Known causal pointer-generator mechanism from approved R5 source SHA f474fdc05cc3f778dbbba16603244c58f506c0aaced7b8dd3a4555054bad6f78. This is a capacity-matched architecture intervention, not novelty or a claim of speedup. Actual base R1 models/upstream files must be byte-identical to frozen R3 baseline files. No source modification to R5 or frozen clean R4 trainer.

Fixed matched protocol: transformer_pointer_copy rank8, parameter target250k (actual249,122 vs baseline249,681), seed601, 600/B4/T256 workflow-only clean original oracle traces, completion+full-vocab action CE, AdamW .003 same LR warmup/cosine/norm clip/thread1. Exactly same train-only clean array/hash and deterministic sampled indices/ID/tensor digest 0f5729ae98c5c4a040d88c9d033f2a5e474cf887efdccffa6a2017cc2e5bca04, 614400 processed positions, 21120 supervised completion + 2400 auxiliary, 2009 unique draws; trainer fails if actual counts/digest differ from baseline. No recovery mix, no final.

Original frozen Transformer dev evaluation reproduced via same model_eval route (24 fixed DEV tasks, case seed4617/reference42017, context256/12 steps/32 command bytes, unrestricted full-vocab greedy). Same case selection/limits/baseline aggregates required. Compare hidden pass at submit, exact patch, invalids, generation validity, submit, steps/tests, context/step limits. Matched processed positions/parameters do not equal matched actual FLOPs (pointer additional quadratic copy scores and mixture).

Independent reviewer marker pins exact source, frozen R5 pointer, R1/R3 actual base files, frozen original train source and prior report SHA, train inputs, expected dev declaration/hash. Confirm R5 scrambled negative-control pair before actual launch. Local checkpoints/marker never publish.

Approved run:
    python -u train_pointer_repair.py       --source repair_r4 --name transformer_pointer_copy --seed 601       --target 250000 --context 256 --batch 4 --steps 600       --objective completion_action --threads 1 --decode-count 24       --approval pointer_repair_approval.json --baseline-report LOCAL_CLEAN_REPORT       --out results-s601-pointer

Five tests passed (source/baseline pins, actual 249122 params finite normalized logprob and causal suffix perturb, exact entire dry sampler digest/counts and unique records, full-vocab CE/masks, strict fixed protocol reject). No actual optimizer/model training in the tests.
