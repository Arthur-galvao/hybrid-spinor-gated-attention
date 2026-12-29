# R3/BPE: paired tokenizer × head-capacity training harness (not trained yet)

New standalone `paired_trainer.py` and `test_paired_trainer.py`. Uses reviewed `train_codec`, R3 `arch.models_tokenizer` and grammar/provenance loader `bench.workflow_eval`. R1/R2/R3 training code unchanged. No model optimization run was performed for this delivery.

## Comparison and data pairing

Four arms at ~250k parameters using D80 and shared Transformer loop topology:

| V | head | unique params (from capacity audit) | expert width |
|---:|---|---:|---:|
| 260 | untied | 249,681 | 61 |
| 260 | tied | 250,001 | 72 |
| 512 | untied | 249,681 | 40 |
| 512 | tied | 249,041 | 61 |

Reallocation of FFN capacity is intentional under iso-parameter budgets; not a pure causal isolation of tying or tokenizer. Tied head has variance-matching scale in the reviewed builder. Identical initial seed across variants does not imply identical parameter tensors or random operation mapping when shapes differ.

- Input routes: hash-pinned R1 code train (2400 documents)/val (600), R3 synthetic workflow train (6000)/dev (800) at 512-context source format. Exact R3 JSONL and NPY train/dev pins checked in addition to previously reviewed rebuild/count checks; no final path opened, no official SWE-bench data. Loader read-only smoke passed for all four sets. BPE fit uses reviewed R1+R2 train-only sample, **not** new R3 workflow train or dev; therefore any OOD tokenizer/domain mismatch is a real observed confound to discuss.
- 1:1 alternating code/workflow batches, total steps must be even. Code sampler chooses a document and a contiguous byte window **inside that document**, at most configured byte budget, adjusting boundaries for complete UTF8 codepoints. Short documents/windows are not dropped. BOS/EOS delimit each artificial sampled window; they represent window boundaries, not necessarily original file boundaries. Uniform document selection with replacement and deterministic independent train/dev namespaces. Workflow source rows sampled unchanged with replacement, train-only. Same stream/step/seed/batch yields identical plaintext bytes for all four arms.
- Each record tokenized independently with action/segment framing. Dynamic right padding to largest actual shifted length per batch per arm; no text truncation based on tokenizer. Context cap 512 shifted positions. If any arm exceeds cap, fail closed. Hash chain of sampled raw records verified equal across arms; compare records/raw and supervised original bytes for train and dev. Corpus byte volume/steps matched, **not tokens, padded positions, FLOPs, latency or optimizer gradient geometry**.
- Track total allocated/padded/actual positions, raw payload bytes, uniquely supervised original payload bytes, supervised target positions, action positions and wall times. Training optimizer AdamW (lr default 3e-4, wd=.1) shared. Loss per code/workflow step = summed framed CE (natural log, EOS included) divided by original supervised bytes; workflow additionally mean raw singleton action CE weighted by common action_weight (default 1). This normalizes the training byte budget but does not equalize semantic information per token or optimizer behavior. Unweighted evaluation BPC excludes auxiliary loss.

## Dev metrics

- Code uses same deterministic sampled val windows at every arm. Report both `payload` and `framed` BPC: sum natural-log NLL / ln(2) / original payload bytes, frames (EOS code) optionally included in numerator, never in denominator. Aggregate sums first, no average of per-token/per-record losses.
- Workflow whole dev set teacher-forced completion CE and BPC (payload-only vs EOS framed) plus independent prefix-only next action. Compare full teacher logits at action position to independently computed prefix-only logits; fail on causal/padding mismatch. Metrics `raw_action_token_correct/valid`, `decoded_leading_byte_correct/valid`, constrained raw action choice accuracy and macro/individual true-action counts. First-byte validity is distinct from correct singleton ID if a merged token includes valid action prefix and more bytes.
- Deterministic subset (default 64 dev rows) receives unrestricted free greedy generation, no gold suffix, fixed **24 original decoded-byte** budget across tokenizers (not 24 BPE tokens), correct context stop. EOS before newline, reserved frame, context exhaustion and byte limit separately counted. Decode whole tokens: if a piece contains newline plus trailing text, retain trailing text so strict grammar rejects it. Never execute commands or open generated paths.
- Exact completion/newline; grammar; parsed action, path, revision, patch value and joint argument correctness. Revision/value denominator includes only applicable target types. These are synthetic state-machine proxy accuracy, not actual SWE patch correctness or coding agent deployment. Same dev row indices across arms. No per-record generated text/IDs, only aggregates and counters.
- Save exclusively a new aggregate JSON (model config, codec resume identity digests, source hashes, counts, metrics, timings, raw batch digest) outside all data roots. No model or optimizer weights/checkpoints, no tokenizer/merge serialization, no raw input/output strings. Training and evaluation happen in memory. No resume support yet.

## CLI and tests

From R3 directory, with PyTorch, NumPy, tokenizers 0.22.1 available and verified data reconstructed:

```sh
python -m unittest -v tokenizer.test_paired_trainer
python -m tokenizer.paired_trainer --steps 100 --seeds 101 102 103 --batch 4 --output tokenizer/aggregate_training_new.json
```

The second command is a future explicit experiment, **not executed here**; select actual step budget and compute device intentionally. Default CPU and single torch thread. Default roots resolve siblings `r1/r2/r3` or `spinor-r1/spinor-r2/spinor-r3`; optional relative `--r1-data`, `--r2-data`, `--r3-data` overrides. Output must be new and outside data dirs. Full dev evaluation is potentially costly even for a small step count (whole 800 workflow rows, deterministic 64 greedy).

Evidence: **8 synthetic mock tests passed**: UTF8 boundaries/no crossing, deterministic stream and same raw volume/hash despite dynamic position count differences, analytical cross-entropy/byte normalization, mock exact workflow action/path/rev/value + grammar/stop aggregates, strict parse rejects junk/invalid UTF8/path traversal strings without execution, noncausal model rejected, four arm setup, and mocked run rejects unpaired raw budget without emitting result. Additionally real read-only load checked 2400/600 code docs and 6000/800 workflow records and sampled two byte batches (no fits or train/model calls). No long training, quality claims, GPU measurements or empirical speedup yet.

Independent review hardening: the CLI snapshots 12 source hashes before any fit/training and verifies equality again before writing the aggregate, including the imported R1/R2/R3 model code, actual vendored upstream triplet, historical tokenizer aggregate and codec/evaluator. It verifies imported upstream locations, runs Torch with one intra-op and one inter-op thread and deterministic algorithms, and records these settings in the aggregate. Tests rerun 8/8; this is source/provenance verification, not a speed measurement.

### Seed501 initial run: failed closed; revised evaluation shape
First seed501 attempt (300 steps per arm, context512, B4, 800 action dev, fixed 24 greedy subset) aborted at the existing strict teacher vs prefix-only action equality gate. No aggregate, checkpoint or partial model score was saved; the silent original CLI did not identify which arm failed. On untrained versions of all four architectures (five synthetic batches each), same-shape future vs padded-prefix action logits were exactly equal, while natural shorter tensors differed by at most 9.54e-7. This diagnostic does **not** establish whether the trained failure arose from floating-point shape variation or actual future sensitivity.

The revised evaluator uses width min(context, max independent prompt-prefix IDs + fixed target reserve 24) per batch. Width does not use target content/length and is shared by teacher, padded-prefix and independently randomized future-suffix probes. Teacher and future perturbation must agree with independent padded-prefix at the unchanged strict tolerance (atol 1e-5, rtol 1e-4); mismatch fails closed with aggregate error diagnostics. Natural shorter prefix vs fixed prefix is reported separately (max absolute/relative difference, affected rows, argmax disagreement). Action scores come from the independent target-free fixed prefix; free generation still uses natural dynamic prefixes and 24 decoded-byte limit. Eval padding now reflects fixed prompt-derived reserve, training still dynamic per arm. Added aggregate-only progress labels of arm/phase/step for diagnosis; no raw text or weights are logged. Nine mock tests pass, including a shape-dependent but otherwise causal toy whose natural-shape discrepancy is measured, and a genuinely future-sensitive model still rejected. Any retry is a new complete paired run of all four arms, with no use of outputs from the aborted run.

## First actual attempt and correction
First seed501 four-arm run failed closed during the prefix-only vs teacher-forced action gate, produced no aggregate result, and was not counted as training evidence. An independent untrained diagnostic could not reproduce a causality mismatch; full training state was not saved. Corrected protocol uses a fixed shape derived only from independent prompts and a public generation reserve, separately perturbs future slots and checks same-shape prefix invariance at unchanged tolerance. Natural-shape numerical drift and argmax differences are separate diagnostics, not a silently relaxed pass. Reviewer approved corrected code (9/9 synthetic tests); the complete same-seed four-arm replay is in progress. No final data, no partial scores, no tokenizer weights/merges export.

Corrected retry completed all four arms; see observations/SEED501_REPORT.md, seed501_pair_retry.json and bpe_comparison.png. Actual matched bytes show V512 untied code BPC improves 3.43%, workflow worsens 7.58%, tied arms worse in this small run. Actual training code positions −47.63%, synthetic R3 workflow positions only −0.56% (domain mismatch). Same-shape causal checks zero drift, one natural-shape tolerance difference, no argmax difference. All near 25% action and 0/24 exact. No model-quality or agentic improvement claim.
