# R4 paired constrained decoding intervention (inference only)

Preregistered comparison: exact local seed601 Transformer checkpoint (249,681 trainable parameters), no update, same fixed 24 category-stratified DEV tasks, context256, max12 steps, max32 command bytes, case seed4617 and reference seed42017. The unrestricted greedy baseline is re-run from identical frozen weights; its aggregate outcome and same-case baseline must match existing preregistered report before accepting result. Report paired success cross-tab (both pass, only unrestricted, only constrained, both fail), not individual project data.

Candidate set: parse only visible inventory header from current prompt. For each listed file enumerate read, all five permitted operation edits, all four constants; additionally T:all and S:all. Count 10n+2 candidates for n inventory files, no filtering based on hidden state, expected patch, target spec, public test feedback or current expression. The model receives the same public prompt as unrestricted decoding, including previous observations. Syntactic legality and inventory membership are guaranteed by construction; semantic repair correctness is not guaranteed.

Score complete commands using mean full-vocabulary causal log probability over UTF-8 command bytes including newline plus EOS, with deterministic lexical tie-break (fixed before evaluating). Candidate rows are right-padded, all target token scores are causal teacher-forced. Independently check first action-boundary logits match prefix-only logits with identical candidate batch/sequence shape and right padding across all candidate rows. No arbitrary execution; selected command goes through existing strict RepairEnv. No truncation: fixed 32 output reserve and full context guard.

Compare unconditional hidden-pass-at-submit, exact patch, submit, mean invalid commands, tests, steps, context/step limits, category scores and paired cross-tab. Record actual candidate count, target tokens, candidate padded positions, prefix-check positions, all model forward calls/processed positions and wall time. Constrained enumeration uses more compute than greedy; call it inference scaffolding, not architecture improvement or comparable throughput without accounting for additional compute.

Require independent approval payload pinned to exact source SHA, immutable checkpoint SHA, prior aggregate report SHA, training source hashes and expected dev file hashes. Local marker and weights never publish. Dev only, final not read. No raw predictions, task IDs, prompts or command strings in aggregate output.

Run tests (mock logits only):
    python -m unittest -v test_constrained_decode.py

Run actual paired inference only after approved marker:
    taskset -c 4 python constrained_decode.py --checkpoint LOCAL_CHECKPOINT       --prior-report LOCAL_REPORT --approval constrained_decode_approval.json       --out seed601_constrained_paired_aggregate.json
