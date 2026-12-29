# Why clipped real-action macro accuracy collapses: prompt-only diagnostic

This is a read-only, CPU scikit-learn diagnostic on the exact approved compact SWE-at-Scale real-trajectory T256 train/dev files, plus a matched-record T512 context ablation. It is not command execution, LLM training, official SWE evaluation, final holdout, or an architecture claim.

## Immutable provenance

Original trajectory review approval marker SHA-256: 6b6a1717aab26ef5c73b184385d853ddcd346a04f793e6444aa223a7012ca121 (marker not staged). Exact allowed JSONL pins:

| File | SHA-256 |
|---|---|
| train_256.jsonl | afb39835d3b2780aadbac0a3299843ff007e3bdf5f731206faee08792842ebe3 |
| dev_256.jsonl | e265c01f1c583de7668ad4c145d7697f858e1697605c4bcf7e35571b7d4e9586 |
| train_512.jsonl | 0499ca2e9acb3f5569520b3b8d2c02fee3609d47cf85cbe3b15f2f44d0730d6f |
| dev_512.jsonl | 2d8f9409bb9c917afe2f6e635ab51b1398788f18fd46b12ce463584dcf3134d5 |

Repo-disjoint train 3348 calls/154 trajectories/10 repos; dev837 calls/34 trajectories/3 repos, action counts R457/W161/T56/S34/O129. No official validation/final records loaded; no raw prompts, feature vocabulary, generated commands, project IDs or per-record predictions exported. Only aggregate source hashes/confusion counts/metrics.

## Frozen T256 probes

TF-IDF char 3–5grams (min_df2, cap50k), word1–2grams (min_df2, cap20k), sublinear term frequency, L2 norm; fixed logistic C1, lbfgs, max_iter500, seed812, unweighted and inverse-frequency balanced. Fit TF-IDF vocabulary/IDF and logits on train only, transform dev only, no hyperparameter selection on dev. Compare char, word, combined on raw prompts; combined scrubbed all/issue-only/history-only. Scrub observed role-linked prior call IDs and exact visible static repo/trajectory strings only; **current target call_id discarded** before features. Position control uses only visible prefix length/role-count/ID-length features with train-fit StandardScaler and same logistic settings.

| T256 probe | raw accuracy | macro action recall |
|---|---:|---:|
| Majority R | 54.60% | 20.00% |
| R5 1200-step vanilla | 54.72% | 20.12% |
| R5 1200-step pointer/copy-scrambled | 54.60% | 20.00% |
| Char+word raw unweighted | 49.46% | 27.86% |
| Char+word raw balanced | 37.87% | 32.40% |
| Char+word scrubbed all balanced | 34.65% | 30.52% |
| Issue-only scrubbed balanced | 20.19% | 21.77% |
| History-only scrubbed balanced | 37.04% | 31.16% |
| Position-only balanced | 13.98% | 23.97% |

Raw balanced combined predicts R183/457, W86/161, T1/56, S14/34, O33/129 correctly: minority134/380 vs vanilla1/380 (pointer and scrambled0). Macro rises at cost of raw accuracy; **balanced classifier raw accuracy below majority** (unweighted issue-only and position-only tie it), and no claim of broad generalization. Issue-only unweighted exactly majority. Previous-action repeat/conditional-prior shallow heuristics no useful improvement; only 22/837 dev prefixes retain a recognized previous assistant command line, zero explicit numeric prior test outcomes identified under conservative syntax heuristic. This is syntax visibility, not proof of semantic history absence.

Label ambiguity: all 34 distinct issue-only dev prefixes have conflicting next-action labels across their calls; raw full prompts have 90 exact duplicate-prefix groups with conflicting labels, 221/837 records (26.4%); empirical group-majority ceiling within this observed sample is 88.89%, scrubbed86.14%, not a Bayes bound. Labels are heuristic shell-text classes; parallel sibling forecasts can have identical prefixes and different valid next calls. Compact clipping may conceal prior commands/test state. Train macro81.34% vs dev32.40% for raw combined balanced also indicates large repository-disjoint distribution gap.

## Matched context ablation

Same approved records aligned by unique exact (trajectory_id,call_id) separately within each split. T256 train3348 matched to3348 of3349 T512 (1 extra excluded); all837 dev matched, 0 label/repository mismatch. Current call ID used for alignment only, discarded from feature extraction. Fixed scrubbed char+word balanced C1; separate train-only vocab/fit per context, same matched train/dev labels and records, no tune.

| Matched scrubbed | T256 | T512 |
|---|---:|---:|
| raw accuracy | 34.65% | 42.53% |
| macro recall | 30.52% | 45.72% |
| macro F1 | .2748 | .4139 |
| recognized previous assistant | 2.63% | 47.19% |
| mean issue bytes | 87 | 215 |
| mean history bytes | 97 | 215 |

Per-class correct counts T256→T512: R152→196/457, W94→89/161, T3→6/56, S11→32/34, O30→33/129. The gain is +15.19pp macro, +7.89pp raw on exactly aligned data; test class remains weak, raw still below majority54.6%. Longer representation retains more source history and issue context, but also greater feature vocabulary; this is a descriptive context/representation ablation, not isolation of a single causal factor or neural context benefit. Repos only 3 dev/34 trajectories, correlated calls.

## Next fixed experiment (plan only)

First run matched T256 vs T512 action learning with exact intersection and frozen train/dev pins, fixed training objective/action weights and model/init/seed; same sampled record sequence using unique aligned key indices (not raw output). At same draws, T512 processes roughly 2× padded positions; report valid/completion/action and processed positions explicitly, no efficiency claim. Optionally separately predeclare compute-matched schedule, but do not mix conclusions. Reserve prior command/state and tool observation budgets in future T256 packing as a distinct intervention, avoiding current-target length or future call ID leakage. Macro/per-class recall, majority baseline, raw accuracy, completion/argument metrics separately. No new model training has been performed for this diagnostic.

## Reproduce

Use local installed NumPy/SciPy/scikit-learn, CPU thread cap:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python diagnose_actions.py --data ../r2/data --out diagnostic_final_aggregate.json
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python matched_context_ablation.py --data ../r2/data --out matched_context_aggregate.json

The final T256 aggregate includes exact source/approval SHA and separately appended prior R5 1200 aggregate reference from its pinned matched summary; no refitting in appending reference. Run tests with R2_DATA=../r2/data python -m unittest -q test_diagnostic.py. Four small tests pass (future call ID scrub invariance, dev-only n-gram excluded, macro definition, approved matched alignment). Review source and both aggregate JSON only; no raw data staging.

Publication packaging adjustment: both scripts now require explicit --data; tests use R2_DATA. These CLI-only changes remove private machine defaults; no metric logic or dataset changed. Aggregate JSON records the original metric-generating source hashes (diagnostic c4176b24...bad2 and context 868fb927...d8e3). STAGE_SHA256.txt lists exact packaged source hashes.
