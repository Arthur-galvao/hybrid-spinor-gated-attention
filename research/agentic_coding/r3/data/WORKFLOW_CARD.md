# R3 temporal overwrite / retry proxy

**Purpose.** A controlled synthetic test for temporal state retrieval, revision-sensitive overwrites, and action/argument prediction. This is not a coding benchmark or a measurement of actual repair success. It does not execute commands, patches, or code.

## Task and representation

An example identifies a random synthetic project, primary and fallback Python file aliases, two acceptable abstract patch variants, and chronological tool observations. Example grammar:

```
P=p102ab37;G=ab/XY;H=r:a:1:Q;w:a:2:X;t:a:2:f;r:c:1:Z;N=
```

The next exact command is `W:a.py:2:Y\n`: after observed version 2 of a.py fails a test, try the other patch variant. This is a constructed example, not a final dataset item.

Events:
- `r:file:revision:value`: observed read
- `w:file:revision:value`: acknowledged write
- `m:file:revision`: external overwrite; known revision but unknown new value
- `x:file:revision`: stale failed write; must read current revision
- `e:file`: missing path; use fallback
- `t:file:revision:p/f/e`: test pass/fail/transient error

The oracle maintains per-file known revision, value, missing flag and most recent applicable test result. Ignore older revisions, invalidate value/test on overwrite or rejected stale write, and ignore tests for a stale revision. If primary is missing, choose fallback; if state is unknown, read; if content is not a patch variant, write first variant; if test fails, write alternate; if test transient or not observed, test; if current known content is a patch variant and same-revision test passed, stop.

Exact outputs:
- R:file.py + newline
- W:file.py:revision:patch_variant + newline
- T:file.py:revision + newline
- S:file.py:revision + newline

Tool history is wholly prior to completion and fits within context; no truncation of required events. Reserve fixed 24 target bytes plus BOS/EOS independent of label/target length. Project identifiers all use `p` followed by seven uniformly sampled hex digits (same format regardless of context/split); generated independently from label except rejection of duplicate IDs. Motif/split labels are metadata only and must not enter model inputs.

## Train, development, final split

At each of context lengths 128, 256 and 512: 6,000 training, 800 development and 800 final records, four actions exactly balanced. All 22,800 project IDs and exact canonical goal/history tuples (even with project identifier removed) are globally disjoint across contexts/splits. No real code, external sources, or benchmark data.

Train/dev histories contain at most one causal motif (missing primary path, stale read, rejected stale write, test failure, transient test error, or overwrite invalidating old passing test). Final examples contain two or three actual causal motifs from 11 novel combinations. Combinations are recognized independently from observed events in the test suite; merely relabeling prompts does not qualify. All component motifs are known to training but final compositions are not. Final must remain inaccessible to model selection/tuning by protocol and be evaluated only once the architecture/training schedule is frozen. Programmatic oracle validation of the generated dataset is not model evaluation.

All contexts include other-file distractor observations, with longer chains at larger contexts (mean approximate final lengths 1.16, 9.45, 23.8 distractor events). This probes memory for relevant previous observations; final examples also tend to have longer causal traces, so action accuracy is not a pure isolation of compositionality or sequence length.

## Metrics and cheap baselines

Measure macro-balanced and raw action exactness, full exact completion including file, revision, patch variant and newline; completion-only CE; per-motif and per-context results. For comparison, report sampled intervals or paired comparisons across examples and random seeds. Random balanced action baseline is 25%. No direct claim about GPU efficiency, real-world agentic coding capability, or abstract mathematical novelty.

| Final context | Latest-event action | Latest-event exact | Latest-relevant action | Latest-relevant exact | Full finite-state oracle |
|---|---:|---:|---:|---:|---:|
| 128 | 45.63% | 25.87% | 79.13% | 71.37% | 100% |
| 256 | 25.13% | 0.00% | 77.62% | 70.63% | 100% |
| 512 | 23.50% | 0.00% | 80.63% | 72.38% | 100% |

The latest-event baseline uses only the final observed event (often an unrelated file at long context). The stronger latest-relevant heuristic knows to choose fallback if a prior missing-primary observation exists and ignores unrelated file observations, but remembers only the last event for active file and does not resolve stale revisions or recover alternate patch correctly. Its high performance is an important shortcut baseline; models should be evaluated against it, not only the weaker baseline.

## Reproduction and checks

`python prepare_workflow.py` writes train/dev/final_{128,256,512}.{jsonl,npy} and workflow_stats.json (numpy required). Byte IDs 0–255 raw UTF-8; PAD=256/BOS=257/EOS=258/SEP=259. Arrays concatenate BOS+prompt+completion+EOS; JSONL provides masks for completion-only objective. All final data is synthetic; preserve protocol lock to prevent tuning on final. No models were trained here.

`python test_workflow.py` checks 12 manually specified causal scenarios, project-ID invariance, independently implemented per-path exact replay of all 22,800 examples, actual motif recognition, no canonical/project overlap, context budget, exact class balance, and byte-array framing/hash. Test passes for all contexts/splits.
