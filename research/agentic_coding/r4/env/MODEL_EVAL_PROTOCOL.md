# R4 dev-only closed-loop model adapter

Use only after independent review and frozen dev evaluation settings. The model interface is causal LongTensor[B,T] -> logits FloatTensor[B,T,260] in the existing byte vocabulary. Source must be explicit repair_r4. Train records and dev private tasks are separate routes; no final route exists.

    from model_eval import load_train_oracle, evaluate_dev
    rows, source_hashes = load_train_oracle(data_path, source="repair_r4")
    # rows work with R2-style completion/action masks; no private task mappings.
    report = evaluate_dev(model, data_path, source="repair_r4",
                          context=512, max_steps=12, max_tokens=32,
                          case_count=64, case_seed=4617, baseline_seed=42017)

The dev host verifies exact pinned task file SHA/count. A model sees only current public textual prompt. Greedy full-vocab bytes generation uses BOS and a fixed 32-byte output reserve, stops on newline or EOS, no truncation. Special token, malformed grammar, invalid UTF-8, or 32-token exhaustion produce a host-defined invalid sentinel, never execution of a partial string. Nonfinite logits fail closed. The strict finite environment parser also handles valid syntax but invalid file inventory. Each attempt consumes one step. Context overflow ends task without invoking model or evaluating hidden tests. Hidden test cases run only when the model submits S:all, and no values/results except terminal aggregate pass/fail leave the host.

Outputs: same selected dev tasks for model and all four reference baselines, same context/step/token caps, selection fixed by seed/category independent of model outcomes. Primary hidden-pass-at-submit is unconditional over all attempted tasks; report submit and conditional pass rates separately. Exact patch, steps, invalid commands, tests, context/step limit, grammar termination and generation stop counts grouped by category. No per-task identifiers, raw commands, prompts, or generated strings enter aggregate report. See model_eval_schema.json.

Mock tests only: python -m unittest -v test_model_eval.py. Eleven tests passed, including fully correct rule-driven byte logits, EOS termination, injection, valid grammar/invalid inventory, no submit, hidden-only regression from distractor corruption, token cap, special token, nonfinite logits, overflow with no model call, forbidden final route and explicit train/dev loaders. No actual model trained/scored, no final task file read by the adapter. The final runner must be separately implemented and frozen after architecture selection.
