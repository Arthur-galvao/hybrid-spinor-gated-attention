# R4 train-only recovery curriculum (separate data arm)

Purpose: address observed seed601 closed-loop failures without changing architecture or heldout tasks. Successful-only baseline submitted 24/24 after one public test but repaired only 2/24; 44 invalid commands. Constrained inference eliminated invalids and repaired 7/24 but still never retried. This arm teaches legal corrective behavior after observed errors; no actual model training or evaluation was performed while preparing it.

## Source and split

Exactly the existing 1,600 R4 **train** host tasks and 6,400 original train oracle records. Load their immutable hashes through the approved clean train-only route and pinned private_train_tasks SHA; no dev/final raw task/trace file is opened. Clean prefix/completion records are preserved unchanged. The 400 dev and 400 final projects remain exactly the original heldout sets. New recovery records use only original train project IDs. Source hashes in recovery_stats.json. The generator and tests reproduce from a directory containing only the five allowed train/task aggregate files; no actual dev or final tasks available.

## Recovery scenarios

All source errors are simulated through the same strict finite RepairEnv (not code or shell execution). The novice prefix is constructed deterministically using only public prompt/observed read values where choices are needed:

1. Invalid read to an absent file from visible inventory complement; E:path observation.
2. Invalid write to an absent file, then explicit public test that fails; E:path and failed T observations, target still unknown.
3. Read real target, infer desired expression from public examples, then novice edits the same faulty field to a different wrong legal value (excluding observed current and desired), followed by explicit failed public T.

Those novice actions are host source events, **never supervised commands**. Only subsequent corrective next commands from the exact public_rule(prompt) are labelled. Teacher receives public issue/observed history alone, not Task, private target mapping, initial unobserved state or hidden tests. Corrective behavior reads before editing when unknown, edits wrong field, retests, submits only when needed file state is observed correct and latest public test passed. S is never labelled immediately after failed test. Source error observations stay chronological. Hidden tests are invoked only by terminal S; they never affect pre-action teacher labels.

We intentionally avoid corrupting a second initially-correct field or adding a second target, preserving the final composition shift. No malformed-source strings appended to prompts; host E:path is sanitized. Wrong edit source events are legal DSL actions but are not training targets.

## Dataset and budget

From all 4,800 task/scenario rollouts, 17,600 corrective candidate records. Fixed T256 budget with 32-byte target reserve, BOS/EOS; all fit, zero filtered, maximum prompt142 bytes. Deterministic sampling quotas select 6,400 recovery records balanced exactly per action (R/W/T/S) and original bug category (op/k): 800 per action/category. R recovery uses the two invalid-path scenarios; W/T/S balanced across all three. Blend with all 6,400 unchanged clean records; deterministic shuffle.

- 12,800 total: 6,400 clean / 6,400 recovery (50/50).
- Every action 3,200; each original bug category 6,400; every type/action/category cell 800.
- Recovery scenario counts: invalid-read 2,402; invalid-write+failed-test 2,396; wrong-edit+failed-test 1,602.
- 1,231,455 byte tokens with frame BOS257+prompt+completion+EOS258, V260; PAD256, SEP259.
- Array SHA-256: 68b8cb80428203761368be19d1ff18fd4c5d5f8d018e2b9c537acbb076ba3ff6.
- JSONL SHA-256: f1018bcf18e6e9e6adedad44464c6a079e0960af4183f547732a161f87eb0b57.

No duplicate record IDs or prompt+completion pairs. Record metadata (type/scenario/novice_steps/category) is selection/measurement only, not model input. No silent truncation.

## Future matched experiment (not trained)

Use same Transformer 249,681, seed601, 600 optimizer steps, B4/T256, completion+first-action loss as original repair-only baseline. Explicit source repair_r4_recovery loads only this distinct training mix; do not overwrite clean source. Separate training approval pins generator, stats, array/JSONL hashes, trainer and heldout declared hashes. Actual sampling counts/digest and input provenance checked. Dry sampler predicts 614,400 processed positions unchanged, 2,400 records (1,202 clean, 1,198 recovery), 2,205 unique, completion 21,100 vs clean21,120 (-0.095%), auxiliary2,400 unchanged, valid227,757 (longer contexts), padding386,643. The same processed budget and near-identical supervised-byte count make a useful comparison, but data distributions differ by design. Report actual counts, not dry estimates.

Use identical fixed24 dev closed-loop cases, context256,12 steps/32 token caps, same baseline policies and seeds. Primary unconditional hidden-pass-at-submit, exact patch, invalid, mean tests, repeated retries, steps/context limit. Factorial decoding comparison unrestricted vs separately constrained inference; do not combine data and constraints as if one intervention. Final untouched; no real coding proficiency or architecture claim.

## Verification and reproduction

Using the CPU torch + numpy environment:

    python recovery_data.py
    python -m unittest -v test_recovery_data.py

Six tests passed: legal causal public teacher with hidden calls instrumented (none before any label), private irrelevant distractor invariance, unobserved initial fault invariance before read, every selected label legal and no S before observed correct target+passing public T, exact class/type/category/source/clean consistency, byte-identical regeneration with only train files present, and dev/final route rejection. Training loader separately checks JSONL/array hashes and reconstructed tokens, and repeats teacher/legality/context validation.

Commit scripts/tests/docs/stats only; raw training arrays and prompts generated locally, no model outputs or weights to publish.
