# R5 pointer scale ladder (code ready; no scale training executed)

New standalone `train_pointer_scale.py` + `test_train_pointer_scale.py`, importing already approved `train_pointer_workflow.py` without modifying it. Scope: **500k and 1M** only, pointer copy and matched scrambled arms; seed401. Launch only after independent reviewer explicitly approves this source and replicated seed402 confirms the effect. CLI requires `--approved-scale` to make that operational acknowledgement explicit; it is not itself proof of external approval.

## Matched protocol and exact counts
- Fixed seed401, context128, B8, 600 steps, alternating code/workflow 1:1, completion+action objective (weight1), AdamW lr=.003 with original schedule, beta .9/.95, wd=.01, clip1, deterministic CPU single intra/inter-op thread. All train bytes/positions sampled by the original reviewed utilities. Evaluate code on 12 fixed dev batches every100 steps, whole 800 workflow dev (teacher forcing) every100, fixed final 24 greedy selected by 31713, same decoder and grammar (never execute).
- Actual pointer params **501,090 @500k**, **1,000,002 @1M**, exact asserts, rank8; matched scrambled equal parameter counts and bit-identical initial tensors under seed401. Both map to same transformer core builder (original pointer source pinned f474fd…). Actual vanilla counts **499,185 @500k** and **1,001,121 @1M**.
- Frozen data/source pins inherited from R5, original trainer hash pin 12d72aa…; verifies actual imported architecture/upstream locations. Rechecks source/data/vanilla report hashes after run before aggregate. Actual sampler reconstruction (no model forward or training) reproduced digest **2de7a6b982a5c24189d177c8fc4d3790a517342f2e6ea0a9d1911bafd561386b**, total positions 614,400, code supervision 307,200, workflow valid 173,605, completion 23,970, actions 2,400, workflow padding 133,595 and supervised unique 331,170 vs auxiliary action 2,400. All exact asserts before valid aggregate.
- Compute not matched by scale or copy head: fixed positions and source bytes are matched, but total parameters and head work vary. CPU timing under concurrency is descriptive, not hardware speedup. Single paired seed401 across scales is scale screening; seed402 effect is replication of earlier small target, not independent large-scale replication.

## Vanilla ladder comparators already measured
The script pins existing reviewed R3 vanilla aggregate report by full SHA and checks protocol, data/source hash-associated sample chain, counts and final dev selection equality before emitting paired metric differences.

| Vanilla target | actual params | code dev NLL | workflow completion NLL | unrestricted action | exact free greedy |
|---|---:|---:|---:|---:|---:|
|500k|499,185|2.163940|0.395039|596/800 (74.5%)|5/24|
|1M|1,001,121|2.055174|0.335217|650/800 (81.25%)|4/24|

Pinned corresponding reports SHA256: 500k cc755e58f4d821cf846e37ac2f096e9c2b7cafed51a88fd6e1368ec913c9f42a; 1M 64d8e01ff38d4538262116001d7934a6712df7e382448eaa051630282673e307. These results are aggregate evidence from earlier vanilla trials, not pointer scale performance. Comparison includes code/completion/action NLL, raw/constrained action, grammar/exact/path/revision/value/joint argument counts, same denominators. Final aggregate embeds only metrics and hashes, no raw predictions.

## Run later, after review and replication

From R5 bench directory with PyTorch/NumPy and reconstructed R1/R3 train/dev data, and the pinned adjacent vanilla reports:

```sh
python -m unittest -v test_train_pointer_scale
python train_pointer_scale.py --approved-scale --source workflow_r3 --name transformer_pointer_copy --target 500000 --seed 401 --schedule code1_workflow1 --objective completion_action
# Only after comparing 500k, choose the 1M target:
python train_pointer_scale.py --approved-scale --source workflow_r3 --name transformer_pointer_copy --target 1000000 --seed 401 --schedule code1_workflow1 --objective completion_action
```

A scale-matched control can replace name with transformer_pointer_scrambled. Can pause at local step with `--stop-after N`, then resume same args with `--resume`, provenance/config pinned via original checkpoint reader (weights_only=True). Default output subtree `results-pointer-scale-local/` is restricted to this private results subtree and refuses symlink escapes; **checkpoint.pt is strictly local, not for publication**. Publish only reviewed aggregate report, not checkpoints, weights, raw data or final records. Resume does not bypass the exact config and source checks. Never modify/run the approved original trainer for this scale experiment.

## Verification
Five tests passed: reject all changed budgets/seed/name/no approval and non-private output; actual 500k/1M matched parameter counts and initial tensor parity with finite normalized distributions, different copy/scramble output on synthetic bytes; actual source+data pins with tamper rejection; actual pinned vanilla comparison with mutated selection/chain rejection; read-only full 600-step raw sampler digest/accounting reconstruction. No optimizer step, model fitting or final reads. Candidate code only pending reviewer/replication; no scale efficacy claims.
