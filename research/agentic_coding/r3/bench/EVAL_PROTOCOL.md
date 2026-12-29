# R3 dev-only evaluator

This adapter intentionally does not modify the pinned R2 trainer or supply a final loader.

    from workflow_eval import load_train_dev, evaluate_dev
    train, dev, source_hashes, baseline = load_train_dev(data_path, 256, source="workflow_r3")
    # R2 agent_batch/agent_loss accept these rows unchanged; use explicit R3 context/source.
    report = evaluate_dev(model, dev, 256, batch_size=8, decode_count=128,
                          decode_seed=31713, baseline=baseline, source="workflow_r3")

decode_count=None evaluates unrestricted generation on all dev rows; a fixed nonnegative sample size deterministically selects action/motif-stratified records independently of model predictions. Report both sample count and matched cheap baseline (same decoded rows), rather than comparing subset exactness to an unmatched full-dev baseline. Teacher-forced scores always use every dev record.

Action: prefix-only logits at the last prefix token; constrained R/W/T/S accuracy and unrestricted 260-token accuracy plus full-vocabulary CE. Verify prefix-only action logits agree numerically with corresponding teacher-forced logits; fail if mismatched, including future label or right-padding effects. Completion CE uses all target bytes plus EOS. Greedy generation is strictly unrestricted; it stops at newline, EOS-before-newline, special token, invalid UTF-8, context, or fixed cap 24. Exact completion includes newline but not EOS; grammar is parsed without execution. Path accuracy denominator is all decoded examples; revision denominator expected W/T/S, value denominator expected W. Joint argument compares all argument fields independent of action; full exact also requires action. Invalid completions count as wrong for all applicable arguments.

Group by gold action, actual prevalidated motif, motif combination and fixed 64-byte prompt-length bins. Every count is aggregate; no project IDs, source prompts, completions, or generated text in reports. aggregate_schema.json describes the output structure. Final records are not loaded by this module, and any non-dev row supplied to evaluation fails. Freeze model/selection schedule and author separate one-time final runner later; never use final for tuning.

Tests: python -m unittest -v test_workflow_eval.py with CPU torch. Nine mock-only tests passed; real train/dev metadata/arrays separately loaded and hashed at T128/T256/T512, no actual model scoring.
